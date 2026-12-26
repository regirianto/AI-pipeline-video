#!/usr/bin/env python3
"""
Batch Episode Runner for ComfyUI API (v2.5 — Cartoon Series + Documentary Engine).

Supports BOTH episode formats:
  - Shot-based ("shots"): t2v, i2v, s2v, ltx25_av, kenburns, stock
  - Segment-based documentary ("segments"): continuous narration spanning multi-clip visuals

Features:
  - Preflight GET /object_info validator BEFORE queueing any GPU job.
  - Staged execution: --stage keyframes | animate | all.
  - Incremental download + idempotent resume via outputs/<episode_id>/manifest.json.
  - Dynamic model-aligned frames (4k+1 Wan2.2 capped <=121f for t2v/i2v, 8k+1 LTX-2.5).
  - Zero-GPU local handling for 'kenburns' (Flux still -> FFmpeg zoompan) and 'stock' (video_ref).

Usage:
  python scripts/run_episode.py --episode episodes/doc01_deep_ocean_template.json --validate-only
  python scripts/run_episode.py --episode episodes/doc01_deep_ocean_template.json --stage keyframes --comfy-url http://127.0.0.1:8188
  python scripts/run_episode.py --episode episodes/doc01_deep_ocean_template.json --stage animate   --comfy-url http://127.0.0.1:8188
"""

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_MAP = {
    "t2v": ROOT / "workflows" / "wf_t2v_wan22.json",
    "i2v": ROOT / "workflows" / "wf_i2v_wan22.json",
    "i2v_14b": ROOT / "workflows" / "wf_i2v_wan22_14b.json",
    "i2v_14b_pro": ROOT / "workflows" / "wf_i2v_wan22_14b_pro.json",
    "i2v_14b_cinema": ROOT / "workflows" / "wf_i2v_wan22_14b_cinema.json",
    "s2v": ROOT / "workflows" / "wf_s2v_talking.json",
    "ltx25_av": ROOT / "workflows" / "wf_ltx25_av.json",
    "keyframe": ROOT / "workflows" / "wf_keyframe_flux.json",
    "keyframe_zimage": ROOT / "workflows" / "wf_keyframe_z_image.json",
    "keyframe_qwen_edit": ROOT / "workflows" / "wf_keyframe_qwen_edit.json",
    "sfx_v2a": ROOT / "workflows" / "wf_sfx_mmaudio.json",
    "sfx_t2a": ROOT / "workflows" / "wf_sfx_mmaudio_text.json",
}
VALID_MODES = {"t2v", "i2v", "i2v_14b", "s2v", "ltx25_av", "kenburns", "stock", "graphic"}
GPU_VIDEO_MODES = {"t2v", "i2v", "i2v_14b", "s2v", "ltx25_av"}
KEYFRAME_MODES = {"i2v", "i2v_14b", "s2v", "kenburns"}
MODEL_INPUT_KEYS = {
    "ckpt_name",
    "unet_name",
    "clip_name",
    "vae_name",
    "lora_name",
    "audio_encoder_name",
    "mmaudio_model",
    "vae_model",
    "synchformer_model",
    "clip_model",
}
MAX_WAN_FRAMES = 121
MAX_WAN14B_FRAMES = 81
WAN14B_FPS = 16
MAX_LTX_FRAMES = 161


def snap_mult16(val: int, minimum: int = 256) -> int:
    return max(minimum, int(round(float(val) / 16.0)) * 16)


VALID_QUALITY_TIERS = {"economy", "pro", "cinema"}


def load_default_quality_tier(config_path: Optional[Path] = None) -> str:
    cfg_path = config_path or (ROOT / "config.yaml")
    if cfg_path.exists():
        for raw in cfg_path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line.startswith("quality_tier:"):
                val = line.split(":", 1)[1].strip().strip('"').strip("'").lower()
                if val in VALID_QUALITY_TIERS:
                    return val
    return "pro"


def resolve_quality_tier(
    episode: dict,
    item: Optional[dict] = None,
    cli_quality: str = "auto",
    default_tier: str = "pro",
) -> str:
    """Resolve effective quality tier ('pro' = Tier 1 720p+6steps+RIFE, 'economy' = 480p+4steps)."""
    if cli_quality and cli_quality != "auto":
        q = cli_quality.strip().lower()
        if q in VALID_QUALITY_TIERS:
            return q
    if item and item.get("quality_tier"):
        q = str(item["quality_tier"]).strip().lower()
        if q in VALID_QUALITY_TIERS:
            return q
    if episode.get("quality_tier"):
        q = str(episode["quality_tier"]).strip().lower()
        if q in VALID_QUALITY_TIERS:
            return q
    return default_tier if default_tier in VALID_QUALITY_TIERS else "pro"


def workflow_key_for_item(mode: str, quality_tier: str = "pro") -> str:
    if mode == "i2v_14b":
        if quality_tier == "cinema":
            return "i2v_14b_cinema"
        if quality_tier == "pro":
            return "i2v_14b_pro"
    return mode


def sampling_params_for_tier(mode: str, quality_tier: str = "pro", item: Optional[dict] = None) -> Dict[str, int]:
    """Return sampler steps, split_step, and RIFE multiplier for the given mode & quality tier."""
    item = item or {}
    if mode == "i2v_14b":
        if quality_tier == "cinema":
            steps = int(item.get("steps", 20))
            split_step = int(item.get("split_step", max(1, steps // 2)))
            rife_mult = int(item.get("rife_multiplier", 2))
            return {"steps": steps, "split_step": split_step, "rife_multiplier": rife_mult}
        if quality_tier == "pro":
            steps = int(item.get("steps", 6))
            split_step = int(item.get("split_step", max(1, steps // 2)))
            rife_mult = int(item.get("rife_multiplier", 2))
            return {"steps": steps, "split_step": split_step, "rife_multiplier": rife_mult}
        steps = int(item.get("steps", 4))
        split_step = int(item.get("split_step", max(1, steps // 2)))
        return {"steps": steps, "split_step": split_step, "rife_multiplier": 1}
    return {"steps": int(item.get("steps", 4)), "split_step": 2, "rife_multiplier": 1}


def render_params_for_mode(
    mode: str,
    width: int,
    height: int,
    fps: int,
    item: dict,
    quality_tier: str = "pro",
) -> Tuple[int, int, int]:
    """Return orientation-aware safe (render_width, render_height, render_fps) for the given mode."""
    if mode == "i2v_14b":
        if quality_tier in ("pro", "cinema"):
            # Tier 1 Pro / Tier 2 Cinema: native 720p (matches 720x1280 Z-Image-Turbo keyframes 1:1)
            if height > width:
                def_w, def_h = 720, 1280
            elif width > height:
                def_w, def_h = 1280, 720
            else:
                def_w, def_h = 960, 960
        else:
            # Economy: 480p sweet spots: 832x480 (landscape), 480x832 (portrait), 640x640 (square)
            if height > width:
                def_w, def_h = 480, 832
            elif width > height:
                def_w, def_h = 832, 480
            else:
                def_w, def_h = 640, 640
        rw = snap_mult16(int(item.get("render_width", def_w)))
        rh = snap_mult16(int(item.get("render_height", def_h)))
        rfps = int(item.get("render_fps", WAN14B_FPS))
        return rw, rh, rfps
    return int(width), int(height), int(fps)


def keyframe_params_for_item(width: int, height: int, mode: str, item: dict) -> Tuple[int, int]:
    """Return multiple-of-16 (kf_width, kf_height) for FLUX.1-schnell keyframes."""
    if item.get("keyframe_width") or item.get("keyframe_height"):
        kw = int(item.get("keyframe_width", width))
        kh = int(item.get("keyframe_height", height))
        return snap_mult16(kw), snap_mult16(kh)
    if mode in ("i2v", "i2v_14b", "s2v"):
        if height > width and height > 1280:
            return 720, 1280
        if width > height and width > 1280:
            return 1280, 720
    return snap_mult16(width), snap_mult16(height)


def compose_item_prompt(style_prefix: str, item: dict, raw_prompt: str) -> str:
    """Combine episode style_prefix with item prompt, honoring use_style_prefix / style_prefix_override."""
    raw_prompt = (raw_prompt or "").strip()
    if item.get("style_prefix_override") is not None:
        prefix = str(item["style_prefix_override"]).strip()
    elif not bool(item.get("use_style_prefix", True)):
        prefix = ""
    else:
        prefix = (style_prefix or "").strip()
    return f"{prefix}, {raw_prompt}".strip(", ") if prefix else raw_prompt


def align_frames(duration_sec: float, fps: int, mode: str) -> int:
    eff_fps = WAN14B_FPS if mode == "i2v_14b" else int(fps)
    raw = math.ceil(max(0.5, float(duration_sec)) * eff_fps)
    if mode == "ltx25_av":
        k = max(3, math.ceil((raw - 1) / 8))
        return min(MAX_LTX_FRAMES, 8 * k + 1)
    if mode in ("kenburns", "stock"):
        return max(12, raw)
    k = max(4, math.ceil((raw - 1) / 4))
    frames = 4 * k + 1
    if mode == "i2v_14b":
        return min(MAX_WAN14B_FRAMES, frames)
    if mode in ("t2v", "i2v"):
        return min(MAX_WAN_FRAMES, frames)
    return frames


def iter_visual_items(episode: dict) -> List[Dict[str, Any]]:
    """Flatten shots OR segments[*].visuals into a uniform ordered list."""
    if episode.get("segments"):
        items: List[Dict[str, Any]] = []
        for seg in episode.get("segments", []):
            seg_id = seg.get("id", "")
            for vis in seg.get("visuals", []):
                entry = dict(vis)
                entry["_segment_id"] = seg_id
                items.append(entry)
        return items
    return [dict(s) for s in episode.get("shots", [])]


def validate_episode(ep_path: Path, allow_mixed_engines: bool = False) -> Tuple[dict, List[str]]:
    """Validate episode JSON schema (shots or segments), single-engine consistency, and workflows."""
    data = json.loads(ep_path.read_text(encoding="utf-8"))
    warnings: List[str] = []

    for key in ("episode_id", "resolution", "fps"):
        if key not in data:
            raise ValueError(f"Missing required episode key: '{key}'")

    has_shots = isinstance(data.get("shots"), list) and bool(data["shots"])
    has_segments = isinstance(data.get("segments"), list) and bool(data["segments"])
    if not has_shots and not has_segments:
        raise ValueError("Episode must contain a non-empty 'shots' or 'segments' list.")
    if has_shots and has_segments:
        raise ValueError("Episode cannot define both 'shots' and 'segments'; choose one format.")

    if has_segments:
        seen_segs: Set[str] = set()
        for sidx, seg in enumerate(data["segments"], 1):
            seg_id = seg.get("id")
            if not seg_id or seg_id in seen_segs:
                raise ValueError(f"Segment #{sidx} has missing or duplicate id: {seg_id!r}")
            seen_segs.add(seg_id)
            if not isinstance(seg.get("visuals"), list) or not seg["visuals"]:
                raise ValueError(f"Segment '{seg_id}' must have a non-empty 'visuals' list.")

    visuals = iter_visual_items(data)
    declared_engine = data.get("engine", "")
    character_refs = data.get("character_refs", {}) or {}
    seen_ids: Set[str] = set()
    engines_used: Set[str] = set()

    for idx, item in enumerate(visuals, 1):
        sid = item.get("id")
        mode = item.get("mode")
        if not sid or sid in seen_ids:
            raise ValueError(f"Visual/shot #{idx} has missing or duplicate id: {sid!r}")
        seen_ids.add(sid)
        if mode not in VALID_MODES:
            raise ValueError(f"Visual '{sid}' has invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}")

        if mode == "stock":
            if not item.get("video_ref"):
                raise ValueError(f"Visual '{sid}' (mode='stock') requires 'video_ref'")
            continue

        if mode == "graphic":
            if not isinstance(item.get("graphic"), dict) or not item["graphic"].get("template"):
                raise ValueError(f"Visual '{sid}' (mode='graphic') requires 'graphic' dict with 'template'")
            continue

        if mode == "kenburns":
            if not (item.get("image_ref") or item.get("generate_keyframe_prompt")):
                raise ValueError(f"Visual '{sid}' (mode='kenburns') requires 'image_ref' or 'generate_keyframe_prompt'")
            continue

        if not item.get("prompt"):
            raise ValueError(f"Visual '{sid}' (mode='{mode}') is missing 'prompt'")
        if mode == "s2v" and not (item.get("dialogue") or item.get("narration") or item.get("audio_ref")):
            raise ValueError(f"Visual '{sid}' (mode='s2v') requires 'dialogue', 'narration', or 'audio_ref'")
        if mode in ("i2v", "i2v_14b", "s2v") and not (item.get("image_ref") or item.get("generate_keyframe_prompt")):
            raise ValueError(f"Visual '{sid}' (mode='{mode}') requires 'image_ref' or 'generate_keyframe_prompt'")

        shot_engine = "ltx25" if mode == "ltx25_av" else "wan22"
        engines_used.add(shot_engine)

        if declared_engine and shot_engine != declared_engine and not allow_mixed_engines:
            raise ValueError(
                f"Visual '{sid}' uses engine '{shot_engine}' (mode='{mode}') which conflicts with "
                f"episode engine='{declared_engine}'. Lock one engine per episode for visual consistency, "
                f"or pass --allow-mixed-engines."
            )

        char_ref = item.get("character_ref")
        if mode in ("i2v", "i2v_14b", "s2v") and not item.get("image_ref"):
            if not char_ref and not has_segments:
                warnings.append(
                    f"Shot '{sid}' ({mode}) generates a keyframe without 'character_ref' or 'image_ref'; "
                    f"consider setting 'character_ref' and running --stage keyframes for visual review."
                )
            elif isinstance(char_ref, str) and character_refs and char_ref not in character_refs and not Path(char_ref).suffix:
                warnings.append(
                    f"Shot '{sid}' references character_ref='{char_ref}' which is not defined in episode 'character_refs'."
                )

    if len(engines_used) > 1:
        msg = (
            f"Episode mixes multiple video engines ({sorted(engines_used)}). "
            "Mixing Wan 2.2 and LTX-2.5 in one episode causes color/lighting shifts and audio dead air."
        )
        if not allow_mixed_engines:
            raise ValueError(msg + " Lock one engine or pass --allow-mixed-engines.")
        warnings.append(msg)

    for wkey, wpath in WORKFLOW_MAP.items():
        if not wpath.exists():
            raise FileNotFoundError(f"Missing workflow template for '{wkey}': {wpath}")
        json.loads(wpath.read_text(encoding="utf-8"))

    return data, warnings


def keyframe_wkey_for_episode(episode: dict) -> str:
    kf_eng = str(episode.get("keyframe_engine", "flux") or "flux").strip().lower()
    if kf_eng in ("qwen_edit", "qwen_image_edit", "keyframe_qwen_edit"):
        return "keyframe_qwen_edit"
    if kf_eng in ("z_image", "z_image_turbo", "zimage"):
        return "keyframe_zimage"
    return "keyframe"


def resolve_subject_ref(episode: dict, item: dict) -> str:
    """Resolve optional item.subject_ref via episode.subject_refs map or direct path."""
    raw = str(item.get("subject_ref") or "").strip()
    if not raw:
        return ""
    refs = episode.get("subject_refs") or {}
    return str(refs.get(raw, raw)).strip()


def keyframe_wkey_for_item(episode: dict, item: dict) -> str:
    """Route items with subject_ref to Qwen-Image-Edit; others use episode default keyframe engine."""
    if resolve_subject_ref(episode, item):
        return "keyframe_qwen_edit"
    return keyframe_wkey_for_episode(episode)


def file_content_digest(path_str: str) -> str:
    if not path_str:
        return ""
    p = resolve_local_path(path_str)
    if not p.exists() or not p.is_file():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def required_workflow_keys(
    episode: dict,
    stage: str,
    allowed_modes: Optional[Set[str]] = None,
    allowed_shots: Optional[Set[str]] = None,
    reuse_existing_sfx: bool = False,
    manifest_shots: Optional[Dict[str, Any]] = None,
    cli_quality: str = "auto",
    default_tier: str = "pro",
) -> List[str]:
    keys: Set[str] = set()
    m_shots = manifest_shots or {}
    for item in iter_visual_items(episode):
        sid = item["id"]
        mode = item["mode"]
        if allowed_modes and mode not in allowed_modes:
            continue
        if allowed_shots and sid not in allowed_shots:
            continue
        st = m_shots.get(sid) or {}
        has_sfx_prompt = bool((item.get("sfx_prompt") or "").strip()) and not (item.get("sfx_ref") or "").strip()
        sfx_already_done = reuse_existing_sfx and st.get("sfx_status") == "done" and file_is_ready(st.get("sfx_file"))
        if stage in ("animate", "all") and has_sfx_prompt and not sfx_already_done:
            keys.add("sfx_t2a" if mode == "kenburns" else "sfx_v2a")
        if mode == "stock":
            continue
        needs_kf = mode in KEYFRAME_MODES and not item.get("image_ref") and bool(item.get("generate_keyframe_prompt"))
        kf_already_done = st.get("keyframe_status") == "done" and file_is_ready(st.get("keyframe_file"))
        if stage in ("keyframes", "all") and needs_kf and not kf_already_done:
            keys.add(keyframe_wkey_for_item(episode, item))
        if stage in ("animate", "all") and mode in GPU_VIDEO_MODES:
            q_tier = resolve_quality_tier(episode, item, cli_quality=cli_quality, default_tier=default_tier)
            keys.add(workflow_key_for_item(mode, q_tier))
    return sorted(keys)


def patch_placeholders(obj: Any, mapping: dict) -> Any:
    """Recursively replace {{PLACEHOLDER}} tokens inside a ComfyUI API workflow JSON."""
    if isinstance(obj, dict):
        return {k: patch_placeholders(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [patch_placeholders(v, mapping) for v in obj]
    if isinstance(obj, str):
        for k, v in mapping.items():
            token = "{{" + k + "}}"
            if obj == token:
                return v
            if token in obj:
                obj = obj.replace(token, str(v))
        return obj
    return obj


def http_json(url: str, payload: Optional[dict] = None, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def preflight_validate_comfyui(comfy_url: str, wf_keys: List[str]) -> None:
    """Fail-fast preflight check against GET /object_info BEFORE queueing any GPU job."""
    if not wf_keys:
        return

    print(f"[preflight] Checking ComfyUI /object_info for workflows: {wf_keys} ...")
    object_info = http_json(f"{comfy_url.rstrip('/')}/object_info", timeout=30)
    errors: List[str] = []

    for wkey in wf_keys:
        wpath = WORKFLOW_MAP[wkey]
        wf = json.loads(wpath.read_text(encoding="utf-8"))
        for node_id, node in wf.items():
            ctype = node.get("class_type", "")
            inputs = node.get("inputs", {})

            if ctype not in object_info:
                errors.append(f"[{wkey}] node #{node_id}: unknown class_type '{ctype}' (missing custom node?)")
                continue

            node_spec = object_info[ctype] or {}
            req_inputs = (node_spec.get("input") or {}).get("required") or {}

            for req_name in req_inputs:
                if req_name not in inputs:
                    errors.append(f"[{wkey}] node #{node_id} ({ctype}): missing required input '{req_name}'")

            for in_name, in_val in inputs.items():
                if in_name in MODEL_INPUT_KEYS and isinstance(in_val, str) and not (in_val.startswith("{{") and in_val.endswith("}}")):
                    spec_entry = req_inputs.get(in_name) or ((node_spec.get("input") or {}).get("optional") or {}).get(in_name)
                    if isinstance(spec_entry, list) and spec_entry and isinstance(spec_entry[0], list):
                        available = spec_entry[0]
                        if in_val not in available:
                            errors.append(
                                f"[{wkey}] node #{node_id} ({ctype}.{in_name}): model '{in_val}' not found on server "
                                f"(available: {available[:6]})"
                            )

    if errors:
        joined = "\n  - ".join(errors)
        raise RuntimeError(
            f"ComfyUI preflight validation FAILED ({len(errors)} issue(s)). Aborting before GPU queue:\n  - {joined}"
        )
    print(f"[preflight] OK! All {len(wf_keys)} required workflow(s) & model weights verified on ComfyUI.")


def upload_file(comfy_url: str, file_path: Path, mime_type: str = "application/octet-stream", retries: int = 3) -> str:
    """Upload image, audio, or video file into ComfyUI's input directory via /upload/image with retries."""
    boundary = "----AntigravityComfyUploadBoundary"
    content = file_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{file_path.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                f"{comfy_url.rstrip('/')}/upload/image",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                info = json.loads(resp.read().decode("utf-8"))
                return info["name"]
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                print(f"  [upload retry {attempt}/{retries}] {file_path.name}: {exc}")
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to upload {file_path.name} after {retries} attempts: {last_err}")


def free_comfy_memory(comfy_url: str) -> None:
    """Ask ComfyUI to unload cached models from VRAM/RAM when switching heavy architectures."""
    try:
        req = urllib.request.Request(
            f"{comfy_url.rstrip('/')}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def queue_and_download(comfy_url: str, workflow: dict, out_dir: Path, stem: str, poll_sec: float = 3.0) -> List[Path]:
    res = http_json(f"{comfy_url.rstrip('/')}/prompt", {"prompt": workflow})
    prompt_id = res["prompt_id"]
    print(f"  [comfy] Queued prompt_id={prompt_id}")

    while True:
        hist = http_json(f"{comfy_url.rstrip('/')}/history/{prompt_id}")
        if prompt_id in hist:
            status_info = hist[prompt_id].get("status", {})
            if status_info.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error for prompt_id={prompt_id}: {status_info}")
            outputs = hist[prompt_id].get("outputs", {})
            saved: List[Path] = []
            for _node_id, node_out in outputs.items():
                for bucket in ("gifs", "videos", "images", "audio"):
                    for item in node_out.get(bucket, []):
                        fname = item["filename"]
                        sub = item.get("subfolder", "")
                        ftype = item.get("type", "output")
                        qs = urllib.parse.urlencode({"filename": fname, "subfolder": sub, "type": ftype})
                        ext = Path(fname).suffix or ".mp4"
                        dest = out_dir / f"{stem}{ext}"
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        urllib.request.urlretrieve(f"{comfy_url.rstrip('/')}/view?{qs}", dest)
                        saved.append(dest)
            return saved
        time.sleep(poll_sec)


def load_manifest(path: Path, episode_id: str) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("shots"), dict):
                return data
        except Exception:
            pass
    return {"episode_id": episode_id, "shots": {}}


def save_manifest_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def compute_hash(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def resolve_local_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ROOT / p)


def file_is_ready(path_str: Optional[str]) -> bool:
    if not path_str:
        return False
    p = resolve_local_path(path_str)
    return p.exists() and p.is_file() and p.stat().st_size > 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run episode JSON visuals against ComfyUI API (v2.5)")
    parser.add_argument("--episode", required=True, help="Path to episode JSON")
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188", help="ComfyUI base URL")
    parser.add_argument(
        "--stage",
        choices=["keyframes", "animate", "all"],
        default="all",
        help="Execution stage: keyframes (inspect first), animate (use approved keyframes), or all",
    )
    parser.add_argument("--modes", default="", help="Optional comma-separated mode filter (e.g. i2v_14b)")
    parser.add_argument("--shots", default="", help="Optional comma-separated visual/shot ID filter (e.g. shot_01_hook)")
    parser.add_argument(
        "--quality",
        choices=["auto", "pro", "cinema", "economy"],
        default="auto",
        help="Quality tier override: pro (720p+6steps+RIFE), cinema (720p Native 20-step cfg=3.5+RIFE), or economy (480p+4steps)",
    )
    parser.add_argument("--reuse-existing-sfx", action="store_true", help="Keep already-generated SFX files instead of re-running MMAudio")
    parser.add_argument("--validate-only", action="store_true", help="Validate episode & workflows without executing")
    parser.add_argument("--allow-mixed-engines", action="store_true", help="Allow mixing Wan 2.2 and LTX-2.5 in one episode")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip GET /object_info preflight check")
    parser.add_argument("--force", action="store_true", help="Ignore manifest.json cache and re-render all items")
    args = parser.parse_args()

    ep_path = Path(args.episode)
    episode, warnings = validate_episode(ep_path, allow_mixed_engines=args.allow_mixed_engines)
    for w in warnings:
        print(f"WARN: {w}")

    ep_id = episode["episode_id"]
    width, height = episode["resolution"]
    fps = int(episode["fps"])
    style_prefix = episode.get("style_prefix", "")
    neg_prompt = episode.get("negative_prompt", "blurry, deformed, watermark, low quality")
    character_refs = episode.get("character_refs", {}) or {}
    visuals = iter_visual_items(episode)

    out_dir = ROOT / "outputs" / ep_id
    kf_dir = out_dir / "keyframes"
    sfx_dir = out_dir / "sfx"
    audio_manifest_path = out_dir / "audio_manifest.json"
    audio_manifest_shots: Dict[str, Any] = {}
    if audio_manifest_path.exists():
        try:
            audio_manifest_shots = json.loads(audio_manifest_path.read_text(encoding="utf-8")).get("shots", {})
        except Exception:
            audio_manifest_shots = {}

    allowed_modes: Optional[Set[str]] = {m.strip() for m in args.modes.split(",") if m.strip()} or None
    allowed_shots: Optional[Set[str]] = {s.strip() for s in args.shots.split(",") if s.strip()} or None
    default_tier = load_default_quality_tier()
    manifest_path = out_dir / "manifest.json"
    existing_manifest = load_manifest(manifest_path, ep_id) if manifest_path.exists() else {"episode_id": ep_id, "shots": {}}

    if args.validate_only:
        modes = [v["mode"] for v in visuals]
        fmt = f"segments({len(episode['segments'])})" if episode.get("segments") else "shots"
        eff_ep_tier = resolve_quality_tier(episode, None, cli_quality=args.quality, default_tier=default_tier)
        wkeys = required_workflow_keys(
            episode,
            args.stage,
            allowed_modes=allowed_modes,
            allowed_shots=allowed_shots,
            reuse_existing_sfx=args.reuse_existing_sfx,
            manifest_shots=existing_manifest.get("shots", {}),
            cli_quality=args.quality,
            default_tier=default_tier,
        )
        print(
            f"VALIDATE OK: episode='{ep_id}' | format={fmt} | engine='{episode.get('engine', 'auto')}' | "
            f"quality_tier='{eff_ep_tier}' | visuals={len(modes)} ({modes}) | {width}x{height}@{fps}fps"
        )
        print(f"WORKFLOWS OK: {len(WORKFLOW_MAP)} templates verified (stage='{args.stage}' uses {wkeys}).")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path, ep_id)

    wf_keys = required_workflow_keys(
        episode,
        args.stage,
        allowed_modes=allowed_modes,
        allowed_shots=allowed_shots,
        reuse_existing_sfx=args.reuse_existing_sfx,
        manifest_shots=manifest.get("shots", {}),
        cli_quality=args.quality,
        default_tier=default_tier,
    )
    if wf_keys and not args.skip_preflight:
        preflight_validate_comfyui(args.comfy_url, wf_keys)

    total_items = len(visuals)
    pending_sfx_jobs: List[Dict[str, Any]] = []
    ran_gpu_video = False
    uploaded_subject_refs: Dict[str, str] = {}
    last_kf_wkey: Optional[str] = None
    ordered_visuals = list(enumerate(visuals, 1))
    if args.stage == "keyframes":
        # 2-Phase Stage A: run Z-Image/FLUX T2I keyframes first, then Qwen-Image-Edit subject_ref keyframes
        # (prevents VRAM thrashing AND allows Qwen shots to reference keyframes generated in sub-pass A1)
        ordered_visuals.sort(key=lambda pair: 1 if keyframe_wkey_for_item(episode, pair[1]) == "keyframe_qwen_edit" else 0)
    for idx, item in ordered_visuals:
        sid = item["id"]
        mode = item["mode"]
        if allowed_modes and mode not in allowed_modes:
            print(f"[{idx}/{total_items}] [FILTER/SKIP] {sid} (mode={mode} not in {sorted(allowed_modes)})")
            continue
        if allowed_shots and sid not in allowed_shots:
            print(f"[{idx}/{total_items}] [FILTER/SKIP] {sid} (shot not in {sorted(allowed_shots)})")
            continue
        seed = int(item.get("seed", 1000 + idx))
        shot_state = manifest["shots"].setdefault(sid, {"mode": mode})
        shot_state["mode"] = mode

        # Determine mode-specific render dimensions, sampling tier & dynamic aligned frames
        q_tier = resolve_quality_tier(episode, item, cli_quality=args.quality, default_tier=default_tier)
        r_width, r_height, r_fps = render_params_for_mode(mode, width, height, fps, item, quality_tier=q_tier)
        s_params = sampling_params_for_tier(mode, quality_tier=q_tier, item=item)
        out_fps = r_fps * int(s_params["rife_multiplier"])
        wf_key = workflow_key_for_item(mode, q_tier)
        am = audio_manifest_shots.get(sid, {})
        if am.get("frames") and (int(am.get("fps", fps)) == r_fps):
            frames = int(am["frames"])
        elif am.get("target_duration_sec"):
            frames = align_frames(float(am["target_duration_sec"]), r_fps, mode)
        else:
            frames = align_frames(float(item.get("duration_sec", 4.0)), r_fps, mode)

        resolved_video_path: Optional[Path] = None

        # ---- LOCAL STOCK FOOTAGE ($0 GPU) ----
        if mode == "stock":
            vref = resolve_local_path(item["video_ref"])
            if not vref.exists():
                raise FileNotFoundError(f"Visual '{sid}' (mode='stock') video_ref not found: {vref}")
            resolved_video_path = vref
            shot_state["video_status"] = "stock_local"
            shot_state["video_file"] = item["video_ref"]
            save_manifest_atomic(manifest_path, manifest)
            print(f"[{idx}/{total_items}] [STOCK LOCAL $0] {sid} -> {item['video_ref']}")
            if args.stage == "keyframes":
                continue
        elif mode == "graphic":
            shot_state["video_status"] = "graphic_local"
            save_manifest_atomic(manifest_path, manifest)
            print(f"[{idx}/{total_items}] [GRAPHIC LOCAL $0] {sid} -> template={item.get('graphic', {}).get('template')}")
            continue
        else:
            # ---- STAGE 1: KEYFRAMES (i2v, s2v, kenburns) ----
            resolved_keyframe_path: Optional[Path] = None
            if mode in KEYFRAME_MODES:
                if item.get("image_ref"):
                    resolved_keyframe_path = resolve_local_path(item["image_ref"])
                    if not resolved_keyframe_path.exists():
                        raise FileNotFoundError(f"Visual '{sid}' image_ref not found: {resolved_keyframe_path}")
                    shot_state["keyframe_status"] = "image_ref"
                    shot_state["keyframe_file"] = item["image_ref"]
                else:
                    char_key = item.get("character_ref", "")
                    char_ref_path = character_refs.get(char_key, char_key) if char_key else ""
                    subj_ref_str = resolve_subject_ref(episode, item)
                    kf_wkey = keyframe_wkey_for_item(episode, item)
                    kf_width, kf_height = keyframe_params_for_item(width, height, mode, item)
                    kf_prompt = compose_item_prompt(style_prefix, item, item["generate_keyframe_prompt"])
                    kf_hash_payload: Dict[str, Any] = {
                        "prompt": kf_prompt,
                        "width": kf_width,
                        "height": kf_height,
                        "seed": seed,
                        "character_ref": char_ref_path,
                    }
                    if kf_wkey != "keyframe":
                        kf_hash_payload["keyframe_wkey"] = kf_wkey
                    if subj_ref_str:
                        kf_hash_payload["subject_ref"] = subj_ref_str
                        kf_hash_payload["subject_ref_digest"] = file_content_digest(subj_ref_str)
                    kf_hash = compute_hash(kf_hash_payload)
                    default_kf_file = kf_dir / f"{sid}_keyframe.png"

                    if args.stage in ("keyframes", "all"):
                        if (
                            not args.force
                            and shot_state.get("keyframe_status") == "done"
                            and shot_state.get("keyframe_hash") == kf_hash
                            and file_is_ready(shot_state.get("keyframe_file"))
                        ):
                            resolved_keyframe_path = resolve_local_path(shot_state["keyframe_file"])
                            print(f"[{idx}/{total_items}] [RESUME/SKIP KEYFRAME] {sid} -> {resolved_keyframe_path.name}")
                        else:
                            if last_kf_wkey is not None and last_kf_wkey != kf_wkey:
                                print(f"  [stage A switch] Unloading {last_kf_wkey} before loading {kf_wkey}...")
                                free_comfy_memory(args.comfy_url)
                            patch_map: Dict[str, Any] = {
                                "PROMPT": kf_prompt,
                                "WIDTH": kf_width,
                                "HEIGHT": kf_height,
                                "SEED": seed,
                                "FILENAME_PREFIX": f"{sid}_keyframe",
                            }
                            if kf_wkey == "keyframe_qwen_edit":
                                if not subj_ref_str:
                                    raise ValueError(f"Visual '{sid}' uses keyframe_qwen_edit but has no 'subject_ref'.")
                                subj_path = resolve_local_path(subj_ref_str)
                                if not subj_path.exists():
                                    raise FileNotFoundError(f"Visual '{sid}' subject_ref not found: {subj_path}")
                                cache_key = str(subj_path.resolve())
                                if cache_key not in uploaded_subject_refs:
                                    mime = "image/jpeg" if subj_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                                    uploaded_subject_refs[cache_key] = upload_file(args.comfy_url, subj_path, mime)
                                patch_map["REF_IMAGE"] = uploaded_subject_refs[cache_key]
                            print(f"[{idx}/{total_items}] Generating keyframe for {sid} (engine={kf_wkey}, mode={mode}, {kf_width}x{kf_height}, seed={seed})...")
                            kf_wf = json.loads(WORKFLOW_MAP[kf_wkey].read_text(encoding="utf-8"))
                            kf_patched = patch_placeholders(kf_wf, patch_map)
                            kf_files = queue_and_download(args.comfy_url, kf_patched, kf_dir, f"{sid}_keyframe")
                            if not kf_files:
                                raise RuntimeError(f"Keyframe generation produced no image for {sid}")
                            resolved_keyframe_path = kf_files[0]
                            last_kf_wkey = kf_wkey
                            shot_state["keyframe_status"] = "done"
                            shot_state["keyframe_hash"] = kf_hash
                            shot_state["keyframe_file"] = str(resolved_keyframe_path.relative_to(ROOT)).replace("\\", "/")
                            save_manifest_atomic(manifest_path, manifest)
                            print(f"  [saved keyframe] {shot_state['keyframe_file']}")
                            if args.stage == "all" and mode == "i2v_14b":
                                free_comfy_memory(args.comfy_url)
                                last_kf_wkey = None
                    else:
                        cand = resolve_local_path(shot_state["keyframe_file"]) if shot_state.get("keyframe_file") else default_kf_file
                        if not cand.exists():
                            raise FileNotFoundError(
                                f"Visual '{sid}' ({mode}) has no approved keyframe at {cand}. "
                                f"Run --stage keyframes first or set 'image_ref' in episode JSON."
                            )
                        resolved_keyframe_path = cand

            if args.stage == "keyframes":
                continue

            # ---- LOCAL KEN BURNS ($0 GPU VIDEO!) ----
            if mode == "kenburns":
                shot_state["video_status"] = "kenburns_local"
                shot_state["frames"] = frames
                save_manifest_atomic(manifest_path, manifest)
                print(
                    f"[{idx}/{total_items}] [KEN BURNS LOCAL $0] {sid} -> "
                    f"{resolved_keyframe_path.name if resolved_keyframe_path else 'keyframe'} "
                    f"(motion={item.get('motion', 'zoom_in')}, rendered locally in assemble_video.py)"
                )
            else:
                # ---- STAGE 2: GPU VIDEO ANIMATE (t2v, i2v, i2v_14b, s2v, ltx25_av) ----
                full_prompt = compose_item_prompt(style_prefix, item, item["prompt"])
                audio_path: Optional[Path] = None
                audio_digest = ""
                if mode == "s2v":
                    cand_audio = am.get("audio_path") or item.get("audio_ref") or f"outputs/{ep_id}/audio/{sid}.wav"
                    audio_path = resolve_local_path(cand_audio)
                    if not audio_path.exists():
                        raise FileNotFoundError(
                            f"Shot '{sid}' (mode='s2v') requires local audio WAV at {audio_path}. "
                            f"Run: python scripts/generate_audio.py --episode {args.episode}"
                        )
                    audio_digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()[:16]

                vid_hash = compute_hash({
                    "mode": mode,
                    "workflow": wf_key,
                    "quality_tier": q_tier,
                    "steps": s_params["steps"],
                    "split_step": s_params["split_step"],
                    "rife_multiplier": s_params["rife_multiplier"],
                    "output_fps": out_fps,
                    "prompt": full_prompt,
                    "negative_prompt": neg_prompt,
                    "width": r_width,
                    "height": r_height,
                    "frames": frames,
                    "fps": r_fps,
                    "seed": seed,
                    "keyframe": str(resolved_keyframe_path.name) if resolved_keyframe_path else "",
                    "audio_digest": audio_digest,
                })

                if (
                    not args.force
                    and shot_state.get("video_status") == "done"
                    and shot_state.get("video_hash") == vid_hash
                    and file_is_ready(shot_state.get("video_file"))
                ):
                    resolved_video_path = resolve_local_path(shot_state["video_file"])
                    print(f"[{idx}/{total_items}] [RESUME/SKIP VIDEO] {sid} -> {shot_state['video_file']}")
                else:
                    rife_tag = f" -> RIFE {s_params['rife_multiplier']}x ({out_fps}fps)" if s_params["rife_multiplier"] > 1 else ""
                    print(
                        f"[{idx}/{total_items}] Animating {sid} "
                        f"(mode={wf_key}, tier={q_tier}, {r_width}x{r_height}, steps={s_params['steps']}, "
                        f"frames={frames}f / {frames / r_fps:.2f}s @ {r_fps}fps{rife_tag})..."
                    )

                    uploaded_ref_name = ""
                    if resolved_keyframe_path is not None:
                        mime = "image/jpeg" if resolved_keyframe_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                        uploaded_ref_name = upload_file(args.comfy_url, resolved_keyframe_path, mime_type=mime)

                    uploaded_audio_name = ""
                    if audio_path is not None:
                        uploaded_audio_name = upload_file(args.comfy_url, audio_path, mime_type="audio/wav")

                    wf_template = json.loads(WORKFLOW_MAP[wf_key].read_text(encoding="utf-8"))
                    wf_patched = patch_placeholders(copy.deepcopy(wf_template), {
                        "PROMPT": full_prompt,
                        "NEGATIVE_PROMPT": neg_prompt,
                        "WIDTH": r_width,
                        "HEIGHT": r_height,
                        "FRAMES": frames,
                        "FPS": r_fps,
                        "OUTPUT_FPS": out_fps,
                        "STEPS": s_params["steps"],
                        "SPLIT_STEP": s_params["split_step"],
                        "RIFE_MULTIPLIER": s_params["rife_multiplier"],
                        "SEED": seed,
                        "IMAGE_NAME": uploaded_ref_name,
                        "AUDIO_NAME": uploaded_audio_name,
                        "DIALOGUE": item.get("dialogue", item.get("narration", "")),
                        "VOICE": item.get("voice", "am_michael"),
                        "FILENAME_PREFIX": sid,
                    })
                    saved = queue_and_download(args.comfy_url, wf_patched, out_dir, sid)
                    if not saved:
                        raise RuntimeError(f"Video generation produced no output file for {sid}")

                    resolved_video_path = saved[0]
                    ran_gpu_video = True
                    shot_state["video_status"] = "done"
                    shot_state["video_hash"] = vid_hash
                    shot_state["quality_tier"] = q_tier
                    shot_state["frames"] = frames
                    shot_state["fps"] = out_fps
                    shot_state["video_file"] = str(resolved_video_path.relative_to(ROOT)).replace("\\", "/")
                    save_manifest_atomic(manifest_path, manifest)
                    print(f"  [saved video] {shot_state['video_file']} (manifest updated)")

        # ---- QUEUE STAGE 2B: DEFER MMAUDIO SFX UNTIL ALL VIDEOS FINISH (ZERO WAN<->MMAUDIO THRASHING) ----
        sfx_prompt = (item.get("sfx_prompt") or "").strip()
        if sfx_prompt and not (item.get("sfx_ref") or "").strip():
            if (
                args.reuse_existing_sfx
                and not args.force
                and shot_state.get("sfx_status") == "done"
                and file_is_ready(shot_state.get("sfx_file"))
            ):
                print(f"  [REUSE EXISTING SFX] {sid} -> {shot_state['sfx_file']}")
                continue
            sfx_dur = round(max(1.0, min(12.0, float(am.get("target_duration_sec") or (frames / float(r_fps))))), 2)
            sfx_wkey = "sfx_v2a" if (resolved_video_path is not None and resolved_video_path.exists()) else "sfx_t2a"
            sfx_hash = compute_hash({
                "wkey": sfx_wkey,
                "sfx_prompt": sfx_prompt,
                "duration": sfx_dur,
                "seed": seed,
                "video_hash": shot_state.get("video_hash", ""),
            })
            if (
                not args.force
                and shot_state.get("sfx_status") == "done"
                and shot_state.get("sfx_hash") == sfx_hash
                and file_is_ready(shot_state.get("sfx_file"))
            ):
                print(f"  [RESUME/SKIP SFX] {sid} -> {shot_state['sfx_file']}")
            else:
                pending_sfx_jobs.append({
                    "sid": sid,
                    "seed": seed,
                    "sfx_prompt": sfx_prompt,
                    "sfx_dur": sfx_dur,
                    "sfx_wkey": sfx_wkey,
                    "sfx_hash": sfx_hash,
                    "video_path": resolved_video_path,
                    "shot_state": shot_state,
                })

    if pending_sfx_jobs:
        if ran_gpu_video:
            print(f"\n[stage 2b] Unloading video models once before batching {len(pending_sfx_jobs)} MMAudio SFX job(s)...")
            free_comfy_memory(args.comfy_url)
        for s_idx, job in enumerate(pending_sfx_jobs, 1):
            sid = job["sid"]
            sfx_wkey = job["sfx_wkey"]
            sfx_dur = job["sfx_dur"]
            print(f"  [SFX {s_idx}/{len(pending_sfx_jobs)} | {sfx_wkey}] Generating MMAudio foley for {sid} ({sfx_dur:.2f}s)...")
            uploaded_vid_name = ""
            if sfx_wkey == "sfx_v2a" and job["video_path"] is not None:
                uploaded_vid_name = upload_file(args.comfy_url, job["video_path"], mime_type="video/mp4")
            sfx_wf = json.loads(WORKFLOW_MAP[sfx_wkey].read_text(encoding="utf-8"))
            sfx_patched = patch_placeholders(copy.deepcopy(sfx_wf), {
                "VIDEO_NAME": uploaded_vid_name,
                "DURATION": sfx_dur,
                "SEED": job["seed"],
                "SFX_PROMPT": job["sfx_prompt"],
                "FILENAME_PREFIX": f"{sid}_sfx",
            })
            sfx_saved = queue_and_download(args.comfy_url, sfx_patched, sfx_dir, sid)
            if not sfx_saved:
                raise RuntimeError(f"MMAudio SFX generation produced no audio file for {sid}")
            st = job["shot_state"]
            st["sfx_status"] = "done"
            st["sfx_hash"] = job["sfx_hash"]
            st["sfx_mode"] = sfx_wkey
            st["sfx_file"] = str(sfx_saved[0].relative_to(ROOT)).replace("\\", "/")
            save_manifest_atomic(manifest_path, manifest)
            print(f"  [saved sfx] {st['sfx_file']} (manifest updated)")

    if args.stage == "keyframes":
        print(f"Keyframes stage complete! Inspect images in: {kf_dir}")
        print("Next: run --stage animate once keyframes are approved.")
    else:
        print(f"Episode '{ep_id}' animation complete! Outputs in: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
