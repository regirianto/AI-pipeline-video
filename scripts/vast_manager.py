#!/usr/bin/env python3
"""Ephemeral Vast.ai GPU Manager (v2.0) with:
- Hidden bandwidth cost guard (inet_down_cost & inet_up_cost)
- Disk >= 120 GB + lazy REQUIRED_MODES detection from episode.json
- Dual-layer anti-boncos destroy: container Vast.ai API watchdog + local finally destroy
- Staged execution support (--stage keyframes | animate | all)

Usage:
  python scripts/vast_manager.py --episode episodes/ep01_milo_apples.json --dry-run
  python scripts/vast_manager.py --episode episodes/ep01_milo_apples.json --stage keyframes --run
  python scripts/vast_manager.py --episode episodes/ep01_milo_apples.json --stage animate --run
  python scripts/vast_manager.py --destroy <INSTANCE_ID>
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

try:
    import yaml
except ImportError:
    yaml = None

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(env_path: Path) -> None:
    """Load KEY=VALUE pairs from local .env into os.environ (without overriding existing env)."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if not key or not val or val in {"your_vastai_api_key_here", "your_hf_token_here"}:
            continue
        if not os.environ.get(key):
            os.environ[key] = val


def load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    cfg: dict = {"vastai": {}, "models": {}, "defaults": {}}
    section = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" ") and line.endswith(":"):
            section = line[:-1].strip()
            cfg.setdefault(section, {})
        elif section and ":" in line:
            k, v = line.split(":", 1)
            v = v.strip().strip('"').strip("'")
            if v.lower() == "true":
                val = True
            elif v.lower() == "false":
                val = False
            else:
                try:
                    val = int(v)
                except ValueError:
                    try:
                        val = float(v)
                    except ValueError:
                        val = v
            cfg[section][k.strip()] = val
    return cfg


def iter_visual_items(episode: dict) -> list[dict]:
    if episode.get("segments"):
        items: list[dict] = []
        for seg in episode.get("segments", []):
            items.extend(seg.get("visuals", []))
        return items
    return list(episode.get("shots", []))


def _manifest_file_ready(path_str: Optional[str]) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    return p.exists() and p.is_file() and p.stat().st_size > 0


def keyframe_mode_for_episode(episode: dict) -> str:
    kf_eng = str(episode.get("keyframe_engine", "flux") or "flux").strip().lower()
    if kf_eng in ("qwen_edit", "qwen_image_edit", "keyframe_qwen_edit"):
        return "keyframe_qwen_edit"
    if kf_eng in ("z_image", "z_image_turbo", "zimage"):
        return "keyframe_zimage"
    return "keyframe"


def keyframe_mode_for_item(episode: dict, shot: dict) -> str:
    if str(shot.get("subject_ref") or "").strip():
        return "keyframe_qwen_edit"
    return keyframe_mode_for_episode(episode)


def resolve_quality_tier(
    episode: dict,
    item: Optional[dict] = None,
    cli_quality: str = "auto",
    default_tier: str = "pro",
) -> str:
    if cli_quality and cli_quality != "auto":
        q = cli_quality.strip().lower()
        if q in ("economy", "pro", "cinema"):
            return q
    if item and item.get("quality_tier"):
        q = str(item["quality_tier"]).strip().lower()
        if q in ("economy", "pro", "cinema"):
            return q
    if episode.get("quality_tier"):
        q = str(episode["quality_tier"]).strip().lower()
        if q in ("economy", "pro", "cinema"):
            return q
    return default_tier if default_tier in ("economy", "pro", "cinema") else "pro"


def compute_dynamic_timeout_minutes(
    episode: dict,
    stage: str,
    cfg_timeout_min: int = 90,
    allowed_modes: Optional[set[str]] = None,
    allowed_shots: Optional[set[str]] = None,
    cli_quality: str = "auto",
    default_tier: str = "pro",
    gpu_name: Optional[str] = None,
) -> int:
    """Scale HARD_TIMEOUT_MIN automatically with pending pro/cinema clip count and selected GPU."""
    if stage == "keyframes":
        return max(45, int(cfg_timeout_min))
    g_upper = (gpu_name or "").upper()
    is_hopper_or_blackwell = any(tok in g_upper for tok in ("H100", "H200", "B200", "PRO 6000", "PRO_6000"))
    cinema_per_clip = 12 if (not g_upper or is_hopper_or_blackwell) else 24
    est_min = 25
    for shot in iter_visual_items(episode):
        sid = shot.get("id", "")
        m = shot.get("mode", "")
        if allowed_modes and m not in allowed_modes:
            continue
        if allowed_shots and sid not in allowed_shots:
            continue
        if m == "i2v_14b":
            q = resolve_quality_tier(episode, shot, cli_quality=cli_quality, default_tier=default_tier)
            est_min += cinema_per_clip if q == "cinema" else (8 if q == "pro" else 4)
        elif m in ("t2v", "i2v", "s2v", "ltx25_av"):
            est_min += 4
    return max(int(cfg_timeout_min), est_min)


def _keyframe_hash_stale(episode: dict, shot: dict, st: dict) -> bool:
    """Return True if shot's keyframe prompt/seed/size differs from manifest keyframe_hash."""
    prev_hash = st.get("keyframe_hash")
    if not prev_hash or not shot.get("generate_keyframe_prompt") or not episode.get("resolution"):
        return False
    try:
        import run_episode as _re_mod
        width, height = episode["resolution"]
        mode = shot.get("mode", "")
        kf_wkey = _re_mod.keyframe_wkey_for_item(episode, shot)
        kf_w, kf_h = _re_mod.keyframe_params_for_item(width, height, mode, shot)
        kf_prompt = _re_mod.compose_item_prompt(
            episode.get("style_prefix", ""), shot, shot["generate_keyframe_prompt"]
        )
        char_refs = episode.get("character_refs", {})
        char_key = shot.get("character_ref", "")
        char_ref_path = char_refs.get(char_key, char_key) if char_key else ""
        subj_ref_str = _re_mod.resolve_subject_ref(episode, shot)
        payload = {
            "prompt": kf_prompt,
            "width": kf_w,
            "height": kf_h,
            "seed": int(shot.get("seed", 1000)),
            "character_ref": char_ref_path,
        }
        if kf_wkey != "keyframe":
            payload["keyframe_wkey"] = kf_wkey
        if subj_ref_str:
            payload["subject_ref"] = subj_ref_str
            payload["subject_ref_digest"] = _re_mod.file_content_digest(subj_ref_str)
        return _re_mod.compute_hash(payload) != prev_hash
    except Exception:
        return True


def compute_required_modes(
    episode: dict,
    stage: str,
    allowed_modes: Optional[set[str]] = None,
    allowed_shots: Optional[set[str]] = None,
    reuse_existing_sfx: bool = False,
    manifest_shots: Optional[dict] = None,
    cli_quality: str = "auto",
    default_tier: str = "pro",
) -> list[str]:
    modes: set[str] = set()
    m_shots = manifest_shots or {}
    for shot in iter_visual_items(episode):
        sid = shot.get("id", "")
        m = shot.get("mode", "")
        if allowed_modes and m not in allowed_modes:
            continue
        if allowed_shots and sid not in allowed_shots:
            continue
        st = m_shots.get(sid) or {}
        has_sfx_prompt = bool((shot.get("sfx_prompt") or "").strip()) and not (shot.get("sfx_ref") or "").strip()
        sfx_already_done = reuse_existing_sfx and st.get("sfx_status") == "done" and _manifest_file_ready(st.get("sfx_file"))
        if stage in ("animate", "all") and has_sfx_prompt and not sfx_already_done:
            modes.add("sfx")
        if m in ("stock", "graphic"):
            continue
        needs_kf = m in ("i2v", "i2v_14b", "s2v", "kenburns") and not shot.get("image_ref")
        kf_already_done = (
            st.get("keyframe_status") == "done"
            and _manifest_file_ready(st.get("keyframe_file"))
            and not _keyframe_hash_stale(episode, shot, st)
        )
        if stage in ("keyframes", "all") and needs_kf and not kf_already_done:
            modes.add(keyframe_mode_for_item(episode, shot))
        if stage in ("animate", "all") and m in ("t2v", "i2v", "i2v_14b", "s2v", "ltx25_av"):
            modes.add(m)
            q_eff = resolve_quality_tier(episode, shot, cli_quality=cli_quality, default_tier=default_tier)
            if m == "i2v_14b" and q_eff in ("pro", "cinema"):
                modes.add("rife")
    return sorted(modes)


def build_search_query(vcfg: dict, gpu_name: str, disk_gb: int, max_dph_override: Optional[float] = None) -> str:
    max_dph = max_dph_override if max_dph_override is not None else vcfg.get("max_dph_usd", 0.85)
    return (
        f"gpu_name={gpu_name} "
        f"num_gpus={vcfg.get('num_gpus', 1)} "
        f"verified=true "
        f"inet_down>={vcfg.get('min_inet_down_mbps', 500)} "
        f"inet_down_cost<={vcfg.get('max_inet_down_cost', 0.005)} "
        f"inet_up_cost<={vcfg.get('max_inet_up_cost', 0.01)} "
        f"disk_space>={disk_gb} "
        f"disk_bw>=500 "
        f"reliability>={vcfg.get('min_reliability', 0.98)} "
        f"cuda_vers>={vcfg.get('min_cuda_version', 12.4)} "
        f"dph<={max_dph} "
        f"rentable=true"
    )


def resolve_vastai_cli() -> str:
    found = shutil.which("vastai")
    if found:
        return found
    py_dir = Path(sys.executable).resolve().parent
    for cand in (py_dir / "Scripts" / "vastai.exe", py_dir / "vastai.exe", py_dir / "vastai"):
        if cand.exists():
            return str(cand)
    return "vastai"


def vastai_cmd(*args: str) -> list[str]:
    cmd = [resolve_vastai_cli(), "--no-color"]
    api_key = os.environ.get("VAST_API_KEY", "").strip()
    if api_key:
        cmd.extend(["--api-key", api_key])
    cmd.extend(args)
    return cmd


def run_cmd(cmd: list[str], capture: bool = True, check: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        cmd,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
        env=env,
    )


BLOCKED_COUNTRY_SUFFIXES = (", CN", ", RU", ", BY", ", IR", ", KP")
# Known throttled, hung-docker, or broken-SSH Vast.ai hosts/offers observed in live runs
BLOCKED_HOST_IDS = {115630, 93197, 134600, 108684}
BLOCKED_OFFER_IDS = {61536397, 49545596, 60834319, 60309203, 60356222, 60356216, 22338209}


def is_allowed_geo(offer: dict) -> bool:
    if int(offer.get("id") or 0) in BLOCKED_OFFER_IDS:
        return False
    if int(offer.get("host_id") or 0) in BLOCKED_HOST_IDS:
        return False
    geo = str(offer.get("geolocation") or "").strip().upper()
    if any(geo.endswith(sfx) for sfx in BLOCKED_COUNTRY_SUFFIXES):
        return False
    if "CHINA" in geo or "RUSSIA" in geo:
        return False
    return True


def gpu_candidates_for_tier(
    vcfg: dict,
    prefer_high_vram: bool = False,
    prefer_48gb_first: bool = False,
    gpu_tier: str = "standard",
) -> list[tuple[str, Optional[float]]]:
    """Return ordered list of (gpu_name, optional_max_dph_usd) candidates."""
    if gpu_tier == "fast":
        # Opsi 2 Fast GPU tier: 80-96 GB Hopper/Blackwell first (up to $1.65/hr), then standard 48 GB fallback
        return [
            ("H100_SXM", 1.65),
            ("H100_PCIE", 1.65),
            ("RTX_PRO_6000", 1.65),
            ("RTX_6000Ada", None),
            ("L40S", None),
            ("RTX_A6000", None),
        ]
    if prefer_48gb_first:
        return [("RTX_6000Ada", None), ("L40S", None), ("RTX_A6000", None), ("A40", None), ("RTX_5090", None)]
    if prefer_high_vram:
        return [("RTX_5090", None), ("RTX_6000Ada", None), ("L40S", None), ("RTX_A6000", None), ("A40", None)]
    return [(str(vcfg.get("gpu_name", "RTX_5090")), None), (str(vcfg.get("fallback_gpu_name", "RTX_4090")), None)]


def search_best_offer(
    vcfg: dict,
    disk_gb: int,
    min_cpu_ram_gb: int = 24,
    prefer_high_vram: bool = False,
    prefer_48gb_first: bool = False,
    gpu_tier: str = "standard",
) -> Optional[dict]:
    candidates = gpu_candidates_for_tier(
        vcfg,
        prefer_high_vram=prefer_high_vram,
        prefer_48gb_first=prefer_48gb_first,
        gpu_tier=gpu_tier,
    )

    for gpu, dph_cap in candidates:
        if not gpu:
            continue
        query = build_search_query(vcfg, gpu, disk_gb, max_dph_override=dph_cap)
        print(f"[vast] Searching offers: {query} (min_cpu_ram={min_cpu_ram_gb}GB)")
        proc = run_cmd(vastai_cmd("search", "offers", query, "-o", "dph+", "--raw"))
        offers = [
            o for o in json.loads(proc.stdout or "[]")
            if is_allowed_geo(o) and (float(o.get("cpu_ram") or 0) / 1024.0) >= min_cpu_ram_gb
        ]
        if offers:
            best = offers[0]
            print(
                f"[vast] Selected offer ID={best['id']} | {best.get('gpu_name')} "
                f"| vram={float(best.get('gpu_ram', 0)) / 1024.0:.0f}GB "
                f"| ${best.get('dph_total', best.get('dph_base', 0)):.3f}/hr "
                f"| ram={float(best.get('cpu_ram', 0)) / 1024.0:.1f}GB "
                f"| down={best.get('inet_down', 0):.0f} Mbps "
                f"| down_cost=${best.get('inet_down_cost', 0):.4f}/GB "
                f"| geo={best.get('geolocation')}"
            )
            return best
    return None


def destroy_instance(instance_id: int) -> None:
    print(f"[vast] DESTROYING instance {instance_id} to stop all billing...")
    try:
        proc = run_cmd(vastai_cmd("destroy", "instance", str(instance_id), "-y"), check=False)
        print(proc.stdout.strip() or proc.stderr.strip())
    except FileNotFoundError:
        print("[vast] ERROR: 'vastai' CLI not found! Destroy instance manually at https://cloud.vast.ai/instances/")


def wait_for_instance_ssh(instance_id: int, timeout_sec: int = 360) -> tuple[str, int]:
    deadline = time.time() + timeout_sec
    missing_count = 0
    while time.time() < deadline:
        proc = run_cmd(vastai_cmd("show", "instance", str(instance_id), "--raw"), check=False)
        if proc.returncode != 0 or not proc.stdout.strip() or proc.stdout.strip() in ("{}", "null", "[]"):
            missing_count += 1
            if missing_count >= 3:
                raise RuntimeError(f"Instance {instance_id} disappeared or self-destroyed during boot (check host speed/status).")
            time.sleep(6)
            continue
        missing_count = 0
        info = json.loads(proc.stdout)
        if not isinstance(info, dict) or not info:
            missing_count += 1
            if missing_count >= 3:
                raise RuntimeError(f"Instance {instance_id} returned empty status (destroyed during boot).")
            time.sleep(6)
            continue
        status = str(info.get("actual_status") or "loading")
        status_msg = str(info.get("status_msg") or "")
        if (
            "invalid hostPort" in status_msg
            or "docker: Error" in status_msg
            or "Error response from daemon" in status_msg
            or "Error: failed to start containers" in status_msg
            or "failed to create task for container" in status_msg
        ):
            raise RuntimeError(f"Vast.ai host failed to start container: {status_msg.strip()}")
        ssh_host = info.get("ssh_host")
        ssh_port = info.get("ssh_port")
        if status == "running" and ssh_host and ssh_port:
            print(f"[vast] Instance {instance_id} running at {ssh_host}:{ssh_port}")
            return str(ssh_host), int(ssh_port)
        short_msg = status_msg.strip().splitlines()[-1][:80] if status_msg.strip() else ""
        print(f"[vast] Waiting for instance {instance_id} (actual_status={status} | {short_msg})...")
        time.sleep(8)
    raise TimeoutError(f"Instance {instance_id} did not become ready within {timeout_sec}s")


def build_container_env_flags(
    hard_timeout_min: int,
    req_modes: list[str],
    api_key: str = "",
    hf_token: str = "",
    redact: bool = False,
) -> str:
    """Build Vast.ai --env string with optional VAST_API_KEY and HF_TOKEN (redacted for display logs)."""
    parts = [
        f"-e HARD_TIMEOUT_MIN={int(hard_timeout_min)}",
        f"-e REQUIRED_MODES={','.join(req_modes)}",
    ]
    if api_key:
        parts.append("-e VAST_API_KEY=<REDACTED>" if redact else f"-e VAST_API_KEY={api_key}")
    if hf_token:
        parts.append("-e HF_TOKEN=<REDACTED>" if redact else f"-e HF_TOKEN={hf_token}")
    return " ".join(parts)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Ephemeral Vast.ai GPU Manager (v2.8)")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    parser.add_argument("--episode", default=str(ROOT / "episodes" / "ep01_milo_apples.json"), help="Episode JSON path")
    parser.add_argument("--stage", choices=["keyframes", "animate", "all"], default="all", help="Pipeline stage to execute")
    parser.add_argument("--modes", default="", help="Optional comma-separated mode filter (e.g. i2v_14b)")
    parser.add_argument("--shots", default="", help="Optional comma-separated visual/shot ID filter passed to run_episode.py")
    parser.add_argument(
        "--quality",
        choices=["auto", "pro", "cinema", "economy"],
        default="auto",
        help="Quality tier override: pro (720p+6steps+RIFE), cinema (720p Native 20-step cfg=3.5+RIFE), or economy (480p+4steps)",
    )
    parser.add_argument(
        "--gpu-tier",
        choices=["standard", "fast"],
        default="standard",
        help="GPU selection tier: standard (RTX 6000Ada/L40S <=$0.85/hr) or fast (H100 80GB / RTX PRO 6000 <=$1.65/hr)",
    )
    parser.add_argument("--reuse-existing-sfx", action="store_true", help="Keep already-generated SFX files instead of re-running MMAudio")
    parser.add_argument("--keep-alive", action="store_true", help="Keep Vast.ai instance alive after a successful run (for fast QA + selective reroll; in-container API watchdog remains armed)")
    parser.add_argument("--reuse-instance", type=int, default=None, help="Attach to an existing running Vast.ai instance ID instead of renting a new GPU")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and commands without renting any GPU")
    parser.add_argument("--run", action="store_true", help="Rent GPU, run episode stage, download incrementally, auto-destroy")
    parser.add_argument("--status", action="store_true", help="Show active Vast.ai instances using .env API key")
    parser.add_argument("--destroy", type=int, default=None, help="Manually destroy a running Vast.ai instance ID")
    args = parser.parse_args()

    if args.status:
        proc = run_cmd(vastai_cmd("show", "instances"), check=False)
        print(proc.stdout.strip() or proc.stderr.strip())
        return proc.returncode

    if args.destroy is not None:
        destroy_instance(args.destroy)
        return 0

    cfg = load_config(Path(args.config))
    vcfg = cfg.get("vastai", {})
    onstart_path = ROOT / "scripts" / "vastai_onstart.sh"
    ep_path = Path(args.episode)

    if not onstart_path.exists():
        print(f"ERROR: Missing onstart script at {onstart_path}", file=sys.stderr)
        return 1
    if not ep_path.exists():
        print(f"ERROR: Missing episode JSON at {ep_path}", file=sys.stderr)
        return 1

    episode = json.loads(ep_path.read_text(encoding="utf-8"))
    allowed_modes = {m.strip() for m in args.modes.split(",") if m.strip()} or None
    allowed_shots = {s.strip() for s in args.shots.split(",") if s.strip()} or None
    default_tier = str((cfg.get("defaults") or {}).get("quality_tier", "pro")).strip().lower()
    eff_quality = resolve_quality_tier(episode, None, cli_quality=args.quality, default_tier=default_tier)
    manifest_shots: dict = {}
    ep_manifest_path = ROOT / "outputs" / episode["episode_id"] / "manifest.json"
    if ep_manifest_path.exists():
        try:
            manifest_shots = json.loads(ep_manifest_path.read_text(encoding="utf-8")).get("shots", {})
        except Exception:
            manifest_shots = {}
    req_modes = compute_required_modes(
        episode,
        args.stage,
        allowed_modes=allowed_modes,
        allowed_shots=allowed_shots,
        reuse_existing_sfx=args.reuse_existing_sfx,
        manifest_shots=manifest_shots,
        cli_quality=args.quality,
        default_tier=default_tier,
    )
    disk_gb = int(vcfg.get("min_disk_gb", 120))
    needs_720p_14b = "i2v_14b" in req_modes and "rife" in req_modes
    eff_gpu_tier = "fast" if (args.gpu_tier == "fast" or (eff_quality == "cinema" and args.stage != "keyframes")) else "standard"
    cands_preview = gpu_candidates_for_tier(
        vcfg,
        prefer_high_vram=("i2v_14b" in req_modes or "s2v" in req_modes),
        prefer_48gb_first=needs_720p_14b,
        gpu_tier=eff_gpu_tier,
    )
    primary_query = build_search_query(vcfg, cands_preview[0][0], disk_gb, max_dph_override=cands_preview[0][1])
    fallback_query = build_search_query(vcfg, cands_preview[1][0], disk_gb, max_dph_override=cands_preview[1][1])
    hard_timeout_min = compute_dynamic_timeout_minutes(
        episode,
        args.stage,
        cfg_timeout_min=int(vcfg.get("hard_timeout_minutes", 90)),
        allowed_modes=allowed_modes,
        allowed_shots=allowed_shots,
        cli_quality=args.quality,
        default_tier=default_tier,
    )

    api_key = os.environ.get("VAST_API_KEY", "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    env_display = build_container_env_flags(
        hard_timeout_min, req_modes, api_key=api_key, hf_token=hf_token, redact=True
    )

    if args.dry_run or not args.run:
        print("=== VAST.AI EPHEMERAL DRY-RUN PLAN v2.8 ($0.00 SPENT) ===")
        print(f"Config          : {args.config}")
        print(f"Episode         : {ep_path} (stage={args.stage}, quality_tier={eff_quality}, gpu_tier={eff_gpu_tier})")
        print(f"Lazy Modes      : {req_modes if req_modes else ['NONE (local-only, $0 GPU!)']}")
        if args.reuse_instance is not None:
            print(f"Reuse Instance  : ID={args.reuse_instance} (skips search & create; attaches via SSH)")
        elif req_modes:
            print(f"Primary query   : vastai search offers \"{primary_query}\" -o \"dph+\"")
            print(f"Fallback query  : vastai search offers \"{fallback_query}\" -o \"dph+\"")
            print(f"Docker image    : {vcfg.get('docker_image')}")
            print(f"Disk            : {disk_gb} GB")
            print(f"Env flags       : {env_display}")
        print(f"Vast.ai CLI     : {resolve_vastai_cli()}")
        print(f"HF Auth         : {'ENABLED (HF_TOKEN set -> faster HuggingFace downloads)' if hf_token else 'ANONYMOUS (set HF_TOKEN in .env for faster downloads)'}")
        print(f"API Watchdog    : {'ARMED (VAST_API_KEY set)' if api_key else 'LOCAL-ONLY (set VAST_API_KEY env to arm in-container API self-destroy)'}")
        if args.keep_alive:
            print(f"Local Guard     : --keep-alive ACTIVE (keeps instance after SUCCESS; still destroys on error; API watchdog stays armed)")
        else:
            print(f"Local Guard     : mandatory finally: vastai destroy instance <ID>")
        print("Status          : DRY-RUN OK")
        return 0

    if not req_modes:
        print(f"[vast] No GPU models required for stage='{args.stage}' (local stock/kenburns only). Skipping Vast.ai rental ($0.00)!")
        run_cmd([
            sys.executable,
            str(ROOT / "scripts" / "run_episode.py"),
            "--episode", str(ep_path),
            "--stage", args.stage,
            "--skip-preflight",
        ], capture=False)
        return 0

    instance_id: Optional[int] = None
    ssh_tunnel: Optional[subprocess.Popen] = None
    run_succeeded = False
    try:
        needs_14b = "i2v_14b" in req_modes or "s2v" in req_modes
        needs_qwen_edit = "keyframe_qwen_edit" in req_modes
        min_ram_gb = 48 if (needs_14b or needs_qwen_edit) else 24

        ssh_host = ""
        ssh_port = 0
        if args.reuse_instance is not None:
            instance_id = int(args.reuse_instance)
            print(f"[vast] Reusing existing instance ID={instance_id} (skipping search & model re-download)...")
            ssh_host, ssh_port = wait_for_instance_ssh(instance_id, timeout_sec=120)
        else:
            # Normalize onstart script to pure LF (\n) for Linux containers
            onstart_lf = onstart_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            onstart_lf_path = ROOT / "scripts" / ".vastai_onstart_lf.tmp"

            for create_try in range(1, 4):
                offer = search_best_offer(
                    vcfg,
                    disk_gb,
                    min_cpu_ram_gb=min_ram_gb,
                    prefer_high_vram=needs_14b,
                    prefer_48gb_first=needs_720p_14b,
                    gpu_tier=eff_gpu_tier,
                )
                if not offer:
                    print("ERROR: No Vast.ai GPU offers matched config.yaml filters.", file=sys.stderr)
                    return 2

                offer_timeout_min = compute_dynamic_timeout_minutes(
                    episode,
                    args.stage,
                    cfg_timeout_min=int(vcfg.get("hard_timeout_minutes", 90)),
                    allowed_modes=allowed_modes,
                    allowed_shots=allowed_shots,
                    cli_quality=args.quality,
                    default_tier=default_tier,
                    gpu_name=str(offer.get("gpu_name") or ""),
                )
                offer_env_runtime = build_container_env_flags(
                    offer_timeout_min,
                    req_modes,
                    api_key=api_key,
                    hf_token=hf_token,
                    redact=False,
                )

                onstart_lf_path.write_bytes(onstart_lf.encode("utf-8"))
                create_cmd = vastai_cmd(
                    "create", "instance", str(offer["id"]),
                    "--image", str(vcfg.get("docker_image")),
                    "--disk", str(disk_gb),
                    "--ssh", "--cancel-unavail",
                    "--env", offer_env_runtime,
                    "--onstart", str(onstart_lf_path),
                    "--raw",
                )
                print(f"[vast] Creating ephemeral instance (attempt {create_try}/3)...")
                try:
                    res = run_cmd(create_cmd, check=False)
                finally:
                    if onstart_lf_path.exists():
                        onstart_lf_path.unlink()

                raw_out = (res.stdout or "").strip()
                if res.returncode == 0 and raw_out.startswith("{"):
                    created = json.loads(raw_out)
                    if created.get("new_contract"):
                        instance_id = int(created["new_contract"])
                        print(f"[vast] Created instance ID={instance_id}")
                        try:
                            ssh_host, ssh_port = wait_for_instance_ssh(instance_id, timeout_sec=360)
                            break
                        except Exception as boot_exc:
                            print(f"[vast] Host boot failed on offer {offer['id']} ({boot_exc}). Destroying & trying next offer...")
                            destroy_instance(instance_id)
                            instance_id = None
                            BLOCKED_OFFER_IDS.add(int(offer["id"]))
                            time.sleep(2)
                            continue
                print(f"[vast] Offer {offer['id']} became unavailable ({raw_out[:120] or (res.stderr or '').strip()[:120]}). Trying next...")
                BLOCKED_OFFER_IDS.add(int(offer["id"]))
                time.sleep(2)

            if instance_id is None or not ssh_host:
                print("ERROR: Failed to create & boot a healthy Vast.ai instance after 3 attempts.", file=sys.stderr)
                return 3

        port = int(vcfg.get("comfyui_port", 8188))

        def open_tunnel() -> subprocess.Popen:
            ssh_cmd = [
                "ssh", "-N",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "BatchMode=yes",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=3",
                "-p", str(ssh_port),
                "-L", f"{port}:127.0.0.1:{port}",
            ]
            ed_key = Path.home() / ".ssh" / "id_ed25519"
            if ed_key.exists():
                ssh_cmd.extend(["-i", str(ed_key)])
            ssh_cmd.append(f"root@{ssh_host}")
            return subprocess.Popen(ssh_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        print(f"[vast] Opening SSH tunnel localhost:{port} -> remote:{port} via {ssh_host}:{ssh_port}...")
        ssh_tunnel = open_tunnel()

        import urllib.request
        comfy_url = f"http://127.0.0.1:{port}"
        ready = False
        ssh_fail_streak = 0
        for attempt in range(300):
            if ssh_tunnel.poll() is not None:
                ssh_fail_streak += 1
                if ssh_fail_streak >= 24:
                    raise RuntimeError(
                        f"SSH tunnel to {ssh_host}:{ssh_port} repeatedly failed/refused ({ssh_fail_streak}x). "
                        f"Destroying broken host {instance_id}."
                    )
                ssh_tunnel = open_tunnel()
            else:
                ssh_fail_streak = 0
            try:
                with urllib.request.urlopen(f"{comfy_url}/system_stats", timeout=3) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            if attempt % 6 == 0:
                print(f"[vast] Waiting for ComfyUI & lazy downloads ({attempt * 5}s elapsed)...")
            if attempt > 0 and attempt % 12 == 0:
                # Peek at remote onstart.log every 60s so slow/failed bootstraps abort immediately instead of burning 25m
                try:
                    peek_cmd = [
                        "ssh",
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "BatchMode=yes",
                        "-o", "ConnectTimeout=5",
                        "-p", str(ssh_port),
                    ]
                    ed_key = Path.home() / ".ssh" / "id_ed25519"
                    if ed_key.exists():
                        peek_cmd.extend(["-i", str(ed_key)])
                    peek_cmd.extend([
                        f"root@{ssh_host}",
                        "tail -n 4 /workspace/onstart.log /workspace/ONSTART_FAILED",
                    ])
                    pr = subprocess.run(peek_cmd, capture_output=True, text=True, timeout=10)
                    out_lines = [
                        ln.strip()
                        for ln in (pr.stdout or "").splitlines()
                        if ln.strip() and not ln.startswith("==>")
                    ]
                    if out_lines:
                        print(f"  [remote] {' | '.join(out_lines[-3:])}")
                    if "ONSTART_FAILED" in (pr.stdout or "") and "EXIT=" in (pr.stdout or ""):
                        raise RuntimeError(
                            f"Remote onstart.sh failed early on instance {instance_id}: {' | '.join(out_lines[-4:])}"
                        )
                except RuntimeError:
                    raise
                except Exception:
                    pass
            time.sleep(5)
        if not ready:
            raise TimeoutError("ComfyUI did not become reachable over SSH tunnel.")

        print(f"[vast] ComfyUI online! Launching run_episode.py (stage={args.stage})...")
        def _build_ep_cmd(stage_name: str) -> list[str]:
            cmd = [
                sys.executable, "-u",
                str(ROOT / "scripts" / "run_episode.py"),
                "--episode", str(ep_path),
                "--comfy-url", comfy_url,
                "--stage", stage_name,
            ]
            if args.modes:
                cmd.extend(["--modes", args.modes])
            if args.shots:
                cmd.extend(["--shots", args.shots])
            if args.quality and args.quality != "auto":
                cmd.extend(["--quality", args.quality])
            if args.reuse_existing_sfx:
                cmd.append("--reuse-existing-sfx")
            return cmd

        has_kf_mode = any(k in req_modes for k in ("keyframe", "keyframe_zimage"))
        has_anim_mode = any(m in req_modes for m in ("t2v", "i2v", "i2v_14b", "s2v", "ltx25_av", "sfx"))
        if args.stage == "all" and has_kf_mode and has_anim_mode:
            print("[vast] Phase 1/2: Generating missing keyframes first (prevents Keyframe <-> Video model thrashing)...")
            run_cmd(_build_ep_cmd("keyframes"), capture=False)
            try:
                free_req = urllib.request.Request(
                    f"{comfy_url}/free",
                    data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(free_req, timeout=15):
                    pass
                print("[vast] Freed keyframe models from ComfyUI VRAM/RAM before video animation.")
            except Exception:
                pass
            print("[vast] Phase 2/2: Animating video clips...")
            run_cmd(_build_ep_cmd("animate"), capture=False)
        else:
            run_cmd(_build_ep_cmd(args.stage), capture=False)

        print("[vast] Stage complete! Incremental outputs & manifest.json saved locally.")
        run_succeeded = True
        return 0
    finally:
        if ssh_tunnel is not None:
            ssh_tunnel.terminate()
        if instance_id is not None:
            if args.keep_alive and run_succeeded:
                print(
                    f"[vast] --keep-alive active: instance ID={instance_id} kept RUNNING for fast QA/reroll.\n"
                    f"  -> Reuse   : python scripts/vast_manager.py --episode {ep_path} --stage {args.stage} --reuse-instance {instance_id} --shots <shot_ids> --run\n"
                    f"  -> Destroy : python scripts/vast_manager.py --destroy {instance_id}\n"
                    f"  -> Safety  : In-container API watchdog remains armed."
                )
            else:
                destroy_instance(instance_id)


if __name__ == "__main__":
    raise SystemExit(main())
