#!/usr/bin/env python3
"""
Pre-Flight Production QA Gate ($0 Local — Run BEFORE Renting Vast.ai GPU!).

Catches the 5 highest-cost production bugs before spending a single cent on GPU:
  1. Static Ken Burns pacing drag (shots exceeding safe max hold duration) & i2v clamping (>5.06s)
  2. Negation triggers ('no fire', 'zero lava', 'zero ocean', etc.) & 'IMAX' watermark triggers inside positive prompts
  3. Recurring named hero/spacecraft shots lacking a `subject_ref` (silhouette drift risk)
  4. Dead-silence windows swallowed by `segment_crossfade_sec`
  5. Local WAV readiness, Mid-Roll duration check (>=8:00 for long-form), raw unnormalized 4-digit years,
     and exact WAV listen-check list for proper nouns / tricky pronunciations.

Usage:
  python scripts/preflight_qa.py --episode episodes/doc04_probes_on_alien_worlds.json
  python scripts/preflight_qa.py --episode episodes/doc04_probes_on_alien_worlds.json --strict
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tts_text_normalizer import normalize_tts_text

_YT_TITLE_MOD: Any = None
_YT_HOOK_MOD: Any = None


def _load_yt_skill_modules() -> Tuple[Any, Any]:
    """Lazy-load local YouTube Creator Skill modules (title.py & hookscore.py)."""
    global _YT_TITLE_MOD, _YT_HOOK_MOD
    if _YT_TITLE_MOD is None:
        t_path = ROOT_DIR / ".agents" / "skills" / "yt-package" / "title.py"
        if t_path.is_file():
            spec = importlib.util.spec_from_file_location("yt_package_title", t_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _YT_TITLE_MOD = mod
    if _YT_HOOK_MOD is None:
        h_path = ROOT_DIR / ".agents" / "skills" / "yt-script" / "hookscore.py"
        if h_path.is_file():
            spec = importlib.util.spec_from_file_location("yt_script_hookscore", h_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _YT_HOOK_MOD = mod
    return _YT_TITLE_MOD, _YT_HOOK_MOD


def extract_opening_hook_line(narration: str) -> str:
    """Extract the opening 0-15s hook span (up to first '?' if within 36 words, else first 1-2 sentences)."""
    text = re.sub(r"\s+", " ", (narration or "").strip())
    if not text:
        return ""
    q_idx = text.find("?")
    if q_idx != -1:
        q_span = text[: q_idx + 1].strip()
        if len(q_span.split()) <= 36:
            return q_span
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if not sentences:
        return text
    cand = sentences[0].strip()
    if len(cand.split()) < 10 and len(sentences) > 1:
        cand2 = f"{cand} {sentences[1].strip()}".strip()
        if len(cand2.split()) <= 28:
            return cand2
    return cand

# Phrases in positive prompts that historically cause diffusion models (Z-Image/Qwen) to draw the forbidden item
_NEG_POSITIVE_RE = re.compile(
    r"\b(?:no|zero|without|never|avoid)\s+(?:fire|lava|magma|flames?|water|ocean|liquid|sun|wheels?|tires?|rings?|people|humans?|astronauts?|text|logos?|explosion|clouds?)\b",
    re.IGNORECASE,
)
_RAW_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-3]\d)\b")
_TRICKY_PROPER_RE = re.compile(
    r"\b(?:Huygens|Philae|Abydos|Agilkia|Venera|Vega|Halley(?:'s)?|DAVINCI|Cassini|Rosetta|Perseverance|Churyumov|Gerasimenko|"
    r"Europa|Enceladus|Ganymede|Callisto|Voyager|Meridiani|Jezer\w+|sols?|67P|SAFER|NASA's|ESA's)\b",
    re.IGNORECASE,
)
_HERO_CRAFT_KEYWORDS = [
    "venera", "opportunity", "perseverance", "curiosity", "huygens",
    "cassini", "philae", "rosetta", "voyager", "clipper", "astronaut",
]


def audit_episode(
    episode: Dict[str, Any],
    audio_manifest: Dict[str, Any] | None = None,
    max_kb_sec: float | None = None,
    max_i2v_sec: float = 5.06,
) -> Dict[str, Any]:
    """Run deterministic pre-flight QA checks on an episode dict + optional audio_manifest."""
    ep_id = episode.get("episode_id", "unknown")
    fmt = str(episode.get("format", "documentary"))
    is_short = "short" in fmt.lower() or (
        int(episode.get("resolution", [1920, 1080])[1])
        > int(episode.get("resolution", [1920, 1080])[0])
    )
    kb_cap = max_kb_sec if max_kb_sec is not None else (8.5 if is_short else 14.5)
    seg_xfade = float(episode.get("segment_crossfade_sec", 0.0))
    end_black = float(episode.get("end_black_sec", 0.0))
    subject_refs = episode.get("subject_refs") or {}

    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    listen_check_wavs: List[Dict[str, Any]] = []

    segs = episode.get("segments") or []
    man_segs = (audio_manifest or {}).get("segments") or {}

    # 1. Check style_prefix for banned 'IMAX' watermark trigger
    style_prefix = str(episode.get("style_prefix", ""))
    if "imax" in style_prefix.lower():
        errors.append({
            "code": "IMAX_WATERMARK_TRIGGER",
            "location": "episode.style_prefix",
            "detail": "Remove 'IMAX' from style_prefix (causes Qwen-Image-Edit to stamp 'IMAX' logos).",
        })

    # 2. Check subject_ref files exist on disk
    for ref_key, rel_path in subject_refs.items():
        ref_full = ROOT_DIR / rel_path
        if not ref_full.is_file():
            errors.append({
                "code": "MISSING_SUBJECT_REF",
                "location": f"subject_refs.{ref_key}",
                "detail": f"Reference image not found on disk: {rel_path}",
            })

    # 2b. YouTube YPP synthetic disclosure & skill packaging gates (active on YouTube episodes)
    title_qa: Optional[Dict[str, Any]] = None
    hook_qa: Optional[Dict[str, Any]] = None
    is_youtube_episode = bool(
        episode.get("title")
        or episode.get("channel")
        or ("altered_synthetic_disclosure" in episode)
    )
    if is_youtube_episode:
        if not bool(episode.get("altered_synthetic_disclosure", False)):
            errors.append({
                "code": "MISSING_SYNTHETIC_DISCLOSURE",
                "location": "episode.altered_synthetic_disclosure",
                "detail": (
                    "Set \"altered_synthetic_disclosure\": true on YouTube episodes so AI reconstructions "
                    "comply with YouTube Partner Program synthetic content policy."
                ),
            })

        title_mod, hook_mod = _load_yt_skill_modules()
        ep_title = str(episode.get("title") or "").strip()
        ep_thumb = str(episode.get("thumbnail_text") or "").strip() or None
        if ep_title and title_mod is not None:
            t_res = title_mod.check(ep_title, ep_thumb)
            title_qa = {
                "title": t_res["title"],
                "chars": t_res["chars"],
                "score": t_res["score"],
                "issues": t_res["issues"],
            }
            if int(t_res["score"]) < 100 or int(t_res["chars"]) > 40:
                issue_str = "; ".join(f"{k}: {m}" for k, m in t_res["issues"]) or f"{t_res['chars']} chars"
                warnings.append({
                    "code": "TITLE_PACKAGING_SUBOPTIMAL",
                    "location": "episode.title",
                    "detail": (
                        f"title.py scored {t_res['score']}/100 ({t_res['chars']} chars; target 100/100 and <=40 mobile chars). "
                        f"Issues: {issue_str}"
                    ),
                })

        if segs and hook_mod is not None:
            hook_line = extract_opening_hook_line(segs[0].get("narration", ""))
            if hook_line:
                parts, verdict, formula_name, _ = hook_mod.score(hook_line)
                verdict_band = hook_mod.band(verdict)
                weakest_prop = min(parts, key=parts.get)
                hook_qa = {
                    "hook": hook_line,
                    "verdict": verdict,
                    "band": verdict_band,
                    "formula": formula_name,
                    "weakest": weakest_prop,
                    "properties": parts,
                }
                min_hook = int(episode.get("min_hook_score", 73))
                if int(verdict) < min_hook:
                    warnings.append({
                        "code": "WEAK_OPENING_HOOK",
                        "location": f"{segs[0]['id']}.narration",
                        "detail": (
                            f"hookscore.py scored {verdict} ({verdict_band} < {min_hook} target; formula={formula_name}; "
                            f"weakest={weakest_prop}: {hook_mod.FIX.get(weakest_prop, '')}). Rewrite opening hook before Stage A."
                        ),
                    })

    total_raw_sec = 0.0
    craft_no_ref: Dict[str, List[str]] = {}
    i2v_count = 0
    kb_count = 0
    graphic_count = 0
    hook_kb_cap = 4.8 if is_short else 7.5
    motion_modes = {"i2v_14b", "i2v", "t2v", "s2v", "ltx25_av"}

    for seg_idx, seg in enumerate(segs):
        sid = seg["id"]
        narr = seg.get("narration", "")
        norm = normalize_tts_text(narr)
        tail_sil = float(seg.get("tail_silence_sec", 0.0))

        # Check dead-silence survival under crossfade
        if tail_sil > 0 and tail_sil < (seg_xfade + 0.50):
            errors.append({
                "code": "SILENCE_SWALLOWED_BY_CROSSFADE",
                "location": sid,
                "detail": (
                    f"tail_silence_sec={tail_sil:.2f}s < segment_crossfade_sec({seg_xfade:.2f}s) + 0.50s. "
                    f"Bump tail_silence_sec >= {seg_xfade + 0.65:.2f}s so pure silence survives."
                ),
            })

        # Check raw 4-digit calendar years left unnormalized by tts_text_normalizer
        raw_years = _RAW_YEAR_RE.findall(norm)
        if raw_years:
            errors.append({
                "code": "UNNORMALIZED_YEAR_IN_TTS",
                "location": sid,
                "detail": (
                    f"Raw 4-digit year(s) {raw_years} survived normalize_tts_text() — "
                    f"Kokoro may say 'nineteen hundred ...'. Fix in tts_text_normalizer.py."
                ),
            })

        # Check em-dash / ellipsis spam in narration display text
        if "—" in narr or "–" in narr:
            warnings.append({
                "code": "DASH_IN_NARRATION",
                "location": sid,
                "detail": "Contains em/en-dash in narration (keep subtitles clean with commas/periods).",
            })

        # Check WAV existence & collect listen-check queue for tricky proper nouns
        m_seg = man_segs.get(sid)
        seg_dur = 0.0
        wav_path = ""
        if m_seg:
            seg_dur = float(m_seg.get("duration_sec", 0.0))
            wav_path = str(m_seg.get("audio_path", ""))
            total_raw_sec += seg_dur
            if wav_path and not (ROOT_DIR / wav_path).is_file() and not Path(wav_path).is_file():
                errors.append({
                    "code": "MISSING_WAV",
                    "location": sid,
                    "detail": f"Audio WAV missing: {wav_path}",
                })
        elif audio_manifest is not None:
            errors.append({
                "code": "SEGMENT_NOT_IN_AUDIO_MANIFEST",
                "location": sid,
                "detail": "Run generate_audio.py before preflight QA.",
            })

        tricky_hits = sorted(set(m.group(0) for m in _TRICKY_PROPER_RE.finditer(narr)))
        if tricky_hits:
            listen_check_wavs.append({
                "segment_id": sid,
                "wav_path": wav_path or f"outputs/{ep_id}/audio/{sid}.wav",
                "terms_to_verify_by_ear": tricky_hits,
            })

        # Per-visual checks
        seg_total_dur = seg_dur + float(seg.get("pad_sec", episode.get("audio_pad_sec", 0.4))) + tail_sil
        seg_visuals = seg.get("visuals") or []
        if is_youtube_episode and seg_idx == 0 and seg_visuals:
            first_mode = str(seg_visuals[0].get("mode", "kenburns"))
            if first_mode not in motion_modes:
                warnings.append({
                    "code": "HOOK_OPENING_NOT_MOTION",
                    "location": f"{sid}/{seg_visuals[0]['id']}",
                    "detail": (
                        f"Opening 0:00 shot uses mode='{first_mode}' instead of real video motion (i2v_14b/i2v/t2v). "
                        f"Static 0:00 openings cause early 5-20s retention dips."
                    ),
                })

        for vis in seg_visuals:
            vid = vis["id"]
            mode = vis.get("mode", "kenburns")
            w = float(vis.get("weight", 1.0))
            est_sec = seg_total_dur * w if seg_dur > 0 else 0.0

            if mode == "i2v_14b":
                i2v_count += 1
                if est_sec > max_i2v_sec + 0.05:
                    errors.append({
                        "code": "I2V_CLAMP_OVERFLOW",
                        "location": f"{sid}/{vid}",
                        "detail": f"Estimated {est_sec:.2f}s > {max_i2v_sec:.2f}s safe 81f cap (causes slow-mo/freeze).",
                    })
            elif mode == "kenburns":
                kb_count += 1
                if est_sec > kb_cap:
                    errors.append({
                        "code": "KENBURNS_TOO_LONG",
                        "location": f"{sid}/{vid}",
                        "detail": f"Static Ken Burns shot holds {est_sec:.2f}s > {kb_cap:.1f}s cap (retention slide risk; split into 2 shots).",
                    })
                elif is_youtube_episode and seg_idx == 0 and est_sec > hook_kb_cap:
                    warnings.append({
                        "code": "HOOK_VISUAL_VELOCITY_LOW",
                        "location": f"{sid}/{vid}",
                        "detail": (
                            f"Opening hook Ken Burns shot holds {est_sec:.2f}s > {hook_kb_cap:.1f}s fast-hook cap. "
                            f"Split into faster cuts (<= {hook_kb_cap:.1f}s) to prevent the 5-20s retention dip."
                        ),
                    })
            elif mode == "graphic":
                graphic_count += 1

            for field in ("generate_keyframe_prompt", "prompt"):
                txt = str(vis.get(field, ""))
                if "imax" in txt.lower():
                    errors.append({
                        "code": "IMAX_WATERMARK_TRIGGER",
                        "location": f"{vid}.{field}",
                        "detail": "Remove 'IMAX' from prompt to avoid watermark stamping.",
                    })
                neg_hits = [m.group(0) for m in _NEG_POSITIVE_RE.finditer(txt)]
                if neg_hits:
                    errors.append({
                        "code": "NEGATION_IN_POSITIVE_PROMPT",
                        "location": f"{vid}.{field}",
                        "detail": f"Remove negative phrase(s) {neg_hits} from positive prompt (causes diffusion hallucination; keep in negative_prompt only).",
                    })

            kp_low = str(vis.get("generate_keyframe_prompt", "")).lower()
            if not vis.get("subject_ref"):
                for kw in _HERO_CRAFT_KEYWORDS:
                    if kw in kp_low:
                        craft_no_ref.setdefault(kw, []).append(vid)
                        break

    # Recurring hero craft without subject_ref -> warning
    for kw, vids in sorted(craft_no_ref.items()):
        if len(vids) >= 3:
            warnings.append({
                "code": "HERO_WITHOUT_SUBJECT_REF",
                "location": kw,
                "detail": (
                    f"'{kw}' appears in {len(vids)} shots without a subject_ref "
                    f"(risk of silhouette drift across shots). Add a commercial-safe ref image before Stage A."
                ),
                "shots": vids,
            })

    est_final_sec = (
        total_raw_sec - seg_xfade * max(0, len(segs) - 1) + end_black
        if total_raw_sec > 0
        else 0.0
    )
    if not is_short and est_final_sec > 0 and est_final_sec < 480.0:
        warnings.append({
            "code": "UNDER_MIDROLL_8MIN",
            "location": "episode.duration",
            "detail": f"Estimated final duration {est_final_sec:.1f}s < 480s (8:00 Mid-Roll Ads threshold).",
        })

    # Optional Bright-0:00 Luma Gate if shot_01 keyframe is already generated on disk
    opening_luma = None
    first_vis = segs[0]["visuals"][0] if (segs and segs[0].get("visuals")) else None
    if first_vis:
        kf_cand = first_vis.get("image_ref")
        if kf_cand:
            kf_path = ROOT_DIR / kf_cand
        else:
            direct_kf = ROOT_DIR / "outputs" / ep_id / f"{first_vis['id']}_keyframe.png"
            sub_kf = ROOT_DIR / "outputs" / ep_id / "keyframes" / f"{first_vis['id']}_keyframe.png"
            kf_path = direct_kf if direct_kf.is_file() else sub_kf
        if kf_path.is_file():
            from qa_video import measure_image_luma
            opening_luma = measure_image_luma(kf_path, is_portrait=is_short)
            if opening_luma.get("exists") and not opening_luma.get("passed"):
                warnings.append({
                    "code": "DARK_OPENING_FRAME",
                    "location": first_vis["id"],
                    "detail": (
                        f"Opening 0:00 frame too dark (mean_luma={opening_luma['mean_luma']}, "
                        f"dark_pct={opening_luma['dark_pct']}%). Shorts/Long-Form swipe-away risk! "
                        f"Use a bright object-filled opening frame."
                    ),
                })

    return {
        "episode_id": ep_id,
        "format": "short" if is_short else "long_form",
        "segments": len(segs),
        "shots_total": i2v_count + kb_count + graphic_count,
        "i2v_shots": i2v_count,
        "kenburns_shots": kb_count,
        "graphic_shots": graphic_count,
        "estimated_final_sec": round(est_final_sec, 2),
        "estimated_final_mmss": f"{int(est_final_sec // 60)}:{est_final_sec % 60:05.2f}" if est_final_sec else "unknown",
        "opening_frame_luma": opening_luma,
        "title_qa": title_qa,
        "hook_qa": hook_qa,
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "mandatory_wav_listen_check": listen_check_wavs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-Flight Production QA Gate ($0 — Run before Vast.ai GPU)")
    parser.add_argument("--episode", required=True, help="Path to episode JSON")
    parser.add_argument("--max-kb-sec", type=float, default=None, help="Override max Ken Burns hold seconds")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors")
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    args = parser.parse_args()

    ep_path = Path(args.episode)
    episode = json.loads(ep_path.read_text(encoding="utf-8"))
    ep_id = episode["episode_id"]
    man_path = ROOT_DIR / "outputs" / ep_id / "audio_manifest.json"
    audio_manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else None

    report = audit_episode(episode, audio_manifest=audio_manifest, max_kb_sec=args.max_kb_sec)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"\n=== PRE-FLIGHT QA [{status}] | {ep_id} ({report['format']}) | "
            f"est={report['estimated_final_mmss']} | shots={report['shots_total']} "
            f"({report['i2v_shots']} i2v + {report['kenburns_shots']} kb + {report.get('graphic_shots', 0)} graphic) ==="
        )
        print(f"Errors: {report['error_count']} | Warnings: {report['warning_count']}")
        if report.get("title_qa"):
            tq = report["title_qa"]
            print(f"Title QA (title.py): {tq['score']}/100 ({tq['chars']} chars) -> \"{tq['title']}\"")
        if report.get("hook_qa"):
            hq = report["hook_qa"]
            print(f"Hook QA (hookscore.py): {hq['verdict']} {hq['band']} ({hq['formula']}) -> \"{hq['hook']}\"")
        if report.get("opening_frame_luma"):
            ol = report["opening_frame_luma"]
            luma_status = "PASS" if ol.get("passed") else "FAIL (DARK 0:00)"
            print(
                f"Opening 0:00 Luma: [{luma_status}] mean={ol.get('mean_luma')} | "
                f"dark={ol.get('dark_pct')}% ({ol.get('image')})"
            )
        if report["errors"]:
            print("\n[BLOCKING ERRORS — FIX BEFORE RENTING GPU]")
            for e in report["errors"]:
                print(f"  X [{e['code']}] {e['location']}: {e['detail']}")
        if report["warnings"]:
            print("\n[WARNINGS — REVIEW BEFORE STAGE A]")
            for w in report["warnings"]:
                print(f"  ! [{w['code']}] {w['location']}: {w['detail']}")
        if report["mandatory_wav_listen_check"]:
            print(f"\n[MANDATORY AUDIO LISTEN-CHECK ({len(report['mandatory_wav_listen_check'])} WAVs)]")
            for item in report["mandatory_wav_listen_check"]:
                print(f"  * {item['wav_path']} -> verify: {', '.join(item['terms_to_verify_by_ear'])}")
        print()

    if not report["passed"]:
        return 1
    if args.strict and report["warning_count"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
