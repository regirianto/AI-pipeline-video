#!/usr/bin/env python3
"""
Local ($0) English TTS, Narration Planner & Dynamic Frame Calculator (v2.5).

Supports BOTH episode formats:
  1. Cartoon / Shot-based ("shots"): per-shot dialogue/narration for s2v, t2v, i2v, kenburns, stock.
  2. Documentary / Narration-first ("segments"): continuous narration audio (10-30s) flowing
     seamlessly across multiple short B-roll visuals (t2v/i2v safely capped <= 121 frames to
     prevent Wan2.2-TI2V-5B OOM/drift; kenburns/stock free duration at $0 GPU video cost).

Also supports:
  - Pre-recorded human / ElevenLabs voiceover via "audio_ref" (skips TTS, probes exact duration).
  - Narration speed/prosody control via "speed" (e.g. 0.94 for calm documentary pacing).
  - Local CPU synthesis via Kokoro-82M (preferred offline) or Microsoft Edge-TTS.

Usage:
  python scripts/generate_audio.py --episode episodes/doc01_deep_ocean_template.json --dry-run
  python scripts/generate_audio.py --episode episodes/doc01_deep_ocean_template.json --engine edge_tts
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
from tts_text_normalizer import normalize_tts_text, strip_pause_markers

_RE_PAUSE_TAG = re.compile(r"\[\s*(\d+(?:\.\d+)?)s\s+pause([^\]]*)\]", re.IGNORECASE)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KOKORO_MODEL_DIR = PROJECT_ROOT / "models" / "kokoro"
KOKORO_ONNX_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
_KOKORO_ONNX_CACHE: Any = None

# Safe frame caps to prevent VRAM OOM & temporal drift
MAX_WAN_FRAMES = 121     # ~5.04s @ 24fps (Wan2.2-TI2V-5B training sweet spot)
MAX_WAN14B_FRAMES = 81   # ~5.06s @ 16fps (Wan2.2-I2V-14B + LightX2V 4-step safe cap)
WAN14B_FPS = 16
MAX_LTX_FRAMES = 161     # ~6.71s @ 24fps (LTX-2.5 FP8 safe cap)

# Friendly mapping from Kokoro voice IDs to Microsoft Edge-TTS English voices
KOKORO_TO_EDGE_VOICE = {
    "am_michael": "en-US-AndrewNeural",
    "am_adam": "en-US-GuyNeural",
    "am_onyx": "en-US-SteffanNeural",
    "am_fenrir": "en-US-ChristopherNeural",
    "af_heart": "en-US-JennyNeural",
    "af_bella": "en-US-AriaNeural",
    "af_sky": "en-US-AnaNeural",
    "bf_emma": "en-GB-SoniaNeural",
    "bm_george": "en-GB-RyanNeural",
    "bm_lewis": "en-GB-ThomasNeural",
}


def load_audio_pad_from_config(config_path: Path, default: float = 0.40) -> float:
    if not config_path.exists():
        return default
    for raw in config_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.startswith("audio_pad_sec:"):
            try:
                return float(line.split(":", 1)[1].strip())
            except ValueError:
                return default
    return default


def engine_for_mode(mode: str, episode_engine: str = "wan22") -> str:
    if mode == "ltx25_av":
        return "ltx25"
    if mode == "i2v_14b":
        return "wan22_14b"
    if mode in ("kenburns", "stock", "graphic"):
        return "local_ffmpeg"
    return episode_engine if episode_engine in ("wan22", "ltx25") else "wan22"


def fps_for_mode(mode: str, episode_fps: int) -> int:
    return WAN14B_FPS if mode == "i2v_14b" else int(episode_fps)


def align_frames(duration_sec: float, fps: int, engine: str, pad_sec: float = 0.0) -> int:
    """
    Compute exact model-aligned frame count:
      - Wan 2.2 (t2v / i2v / s2v): 4k + 1 (minimum 17 frames)
      - LTX-2.5 (ltx25_av):        8k + 1 (minimum 25 frames)
      - local_ffmpeg (kenburns/stock): exact integer frames
    """
    total_sec = max(0.5, float(duration_sec) + float(pad_sec))
    raw_frames = math.ceil(total_sec * int(fps))
    if engine == "local_ffmpeg":
        return max(12, raw_frames)
    if engine in ("ltx25", "ltx25_av"):
        k = max(3, math.ceil((raw_frames - 1) / 8))
        return 8 * k + 1
    k = max(4, math.ceil((raw_frames - 1) / 4))
    return 4 * k + 1


def clamp_video_frames(frames: int, mode: str, engine: str) -> Tuple[int, bool]:
    """Clamp t2v/i2v/i2v_14b frames to safe model limits to prevent OOM/temporal drift."""
    if mode in ("kenburns", "stock", "graphic", "s2v"):
        return frames, False
    if engine in ("ltx25", "ltx25_av") and frames > MAX_LTX_FRAMES:
        return MAX_LTX_FRAMES, True
    if engine == "wan22_14b" and frames > MAX_WAN14B_FRAMES:
        return MAX_WAN14B_FRAMES, True
    if engine == "wan22" and frames > MAX_WAN_FRAMES:
        return MAX_WAN_FRAMES, True
    return frames, False


def probe_audio_duration(audio_path: Path) -> float:
    """Measure exact audio duration in seconds via ffprobe, with stdlib wave fallback."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            try:
                return float(res.stdout.strip())
            except ValueError:
                pass

    if audio_path.suffix.lower() == ".wav":
        with wave.open(str(audio_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                return frames / float(rate)

    raise RuntimeError(f"Could not determine duration for {audio_path} (install ffprobe or provide WAV)")


def estimate_dialogue_duration(text: str, speed: float = 1.0, words_per_sec: float = 2.45) -> float:
    words = [w for w in text.strip().split() if w]
    if not words:
        return 1.5
    eff_wps = max(1.2, words_per_sec * max(0.5, float(speed)))
    punct_pause = 0.22 * sum(text.count(p) for p in ".!?") + 0.10 * text.count(",")
    return round(max(1.4, len(words) / eff_wps + punct_pause), 2)


def dialogue_hash(dialogue: str, voice: str, engine: str, speed: float = 1.0) -> str:
    payload = f"{engine}|{voice}|{speed:.3f}|{dialogue.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def resolve_local_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _ensure_kokoro_onnx_files() -> Tuple[Path, Path]:
    KOKORO_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = KOKORO_MODEL_DIR / "kokoro-v1.0.onnx"
    voices_path = KOKORO_MODEL_DIR / "voices-v1.0.bin"
    for url, dest in ((KOKORO_ONNX_URL, model_path), (KOKORO_VOICES_URL, voices_path)):
        if not dest.exists() or dest.stat().st_size < 100_000:
            print(f"  [kokoro-onnx] Downloading Apache 2.0 model file: {dest.name} ...")
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
    return model_path, voices_path


def synthesize_kokoro(text: str, voice: str, out_wav: Path, speed: float = 1.0) -> None:
    """Generate 24kHz mono WAV using local Apache 2.0 Kokoro-82M (kokoro-onnx preferred, else PyTorch kokoro)."""
    global _KOKORO_ONNX_CACHE
    try:
        from kokoro_onnx import Kokoro  # type: ignore
        import soundfile as sf  # type: ignore

        if _KOKORO_ONNX_CACHE is None:
            model_path, voices_path = _ensure_kokoro_onnx_files()
            _KOKORO_ONNX_CACHE = Kokoro(str(model_path), str(voices_path))

        lang = "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"
        samples, sample_rate = _KOKORO_ONNX_CACHE.create(text, voice=voice, speed=float(speed), lang=lang)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), samples, int(sample_rate), subtype="PCM_16")
        return
    except ImportError:
        pass

    try:
        from kokoro import KPipeline  # type: ignore
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Kokoro-82M not installed locally. Install with: pip install kokoro-onnx soundfile"
        ) from exc

    lang_code = "b" if voice.startswith(("bf_", "bm_")) else "a"
    pipeline = KPipeline(lang_code=lang_code)
    chunks = []
    for _, _, audio in pipeline(text, voice=voice, speed=float(speed)):
        chunks.append(audio)
    if not chunks:
        raise RuntimeError("Kokoro produced empty audio")
    full_audio = np.concatenate(chunks)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), full_audio, 24000, subtype="PCM_16")


def synthesize_edge_tts(text: str, voice: str, out_wav: Path, speed: float = 1.0) -> None:
    """Generate 24kHz mono WAV using edge-tts + ffmpeg, supporting speed -> rate conversion."""
    edge_voice = voice if "Neural" in voice else KOKORO_TO_EDGE_VOICE.get(voice, "en-US-AndrewNeural")
    rate_pct = int(round((float(speed) - 1.0) * 100))
    rate_str = f"{rate_pct:+d}%"

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required on PATH to convert Edge-TTS output to 24kHz WAV")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_wav.with_suffix(".tmp.mp3")

    try:
        import asyncio
        import edge_tts  # type: ignore

        async def _run() -> None:
            comm = edge_tts.Communicate(text, voice=edge_voice, rate=rate_str)
            await comm.save(str(tmp_mp3))

        asyncio.run(_run())
    except ImportError:
        edge_cli = shutil.which("edge-tts")
        if not edge_cli:
            raise ImportError(
                "edge-tts not installed locally. Install with: pip install edge-tts"
            )
        res = subprocess.run(
            [edge_cli, "--voice", edge_voice, f"--rate={rate_str}", "--text", text, "--write-media", str(tmp_mp3)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"edge-tts CLI failed: {res.stderr.strip()}")

    conv = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(tmp_mp3),
            "-ac", "1", "-ar", "24000", "-sample_fmt", "s16",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
    )
    if tmp_mp3.exists():
        tmp_mp3.unlink()
    if conv.returncode != 0:
        raise RuntimeError(f"ffmpeg WAV conversion failed: {conv.stderr[-400:]}")


def parse_pause_chunks(text: str) -> List[Tuple[str, Any]]:
    """
    Split text containing inline [0.3s pause] / [1.8s pause for ...] markers into
    an ordered sequence of ('speech', normalized_text) and ('pause', seconds_float).
    """
    parts: List[Tuple[str, Any]] = []
    pos = 0
    for m in _RE_PAUSE_TAG.finditer(text or ""):
        before = (text[pos:m.start()] or "").strip()
        if before:
            norm = normalize_tts_text(before)
            if norm:
                parts.append(("speech", norm))
        pause_sec = max(0.05, float(m.group(1)))
        parts.append(("pause", pause_sec))
        pos = m.end()
    tail = (text[pos:] or "").strip()
    if tail:
        norm = normalize_tts_text(tail)
        if norm:
            parts.append(("speech", norm))
    return parts


def _stitch_wav_chunks(chunk_items: List[Tuple[str, Any]], out_wav: Path) -> None:
    """Concatenate 24kHz mono PCM16 WAV chunks and exact silence spans into out_wav."""
    sample_rate = 24000
    nchannels = 1
    sampwidth = 2
    pcm_blocks: List[bytes] = []

    for kind, val in chunk_items:
        if kind == "wav":
            with wave.open(str(val), "rb") as wf:
                sample_rate = wf.getframerate()
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                pcm_blocks.append(wf.readframes(wf.getnframes()))
        elif kind == "pause":
            n_frames = max(1, int(round(float(val) * sample_rate)))
            pcm_blocks.append(b"\x00" * (n_frames * nchannels * sampwidth))

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(sample_rate)
        for blk in pcm_blocks:
            out_wf.writeframes(blk)


def synthesize_audio(text: str, voice: str, out_wav: Path, engine: str, speed: float = 1.0) -> str:
    def _synth_single(chunk_text: str, dest: Path) -> str:
        if engine == "kokoro":
            synthesize_kokoro(chunk_text, voice, dest, speed=speed)
            return "kokoro"
        if engine == "edge_tts":
            synthesize_edge_tts(chunk_text, voice, dest, speed=speed)
            return "edge_tts"
        try:
            synthesize_kokoro(chunk_text, voice, dest, speed=speed)
            return "kokoro"
        except ImportError:
            try:
                synthesize_edge_tts(chunk_text, voice, dest, speed=speed)
                return "edge_tts"
            except ImportError as exc:
                raise RuntimeError(
                    "No local TTS engine installed. Install either:\n"
                    "  pip install kokoro soundfile    (offline, best voice control)\n"
                    "  pip install edge-tts            (lightweight, fast English voices)"
                ) from exc

    if not _RE_PAUSE_TAG.search(text or ""):
        return _synth_single(text, out_wav)

    tokens = parse_pause_chunks(text)
    if not tokens:
        return _synth_single(strip_pause_markers(text), out_wav)

    used_engine = engine
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        stitch_items: List[Tuple[str, Any]] = []
        for idx, (kind, val) in enumerate(tokens):
            if kind == "speech":
                part_wav = tmp_dir / f"part_{idx:02d}.wav"
                used_engine = _synth_single(str(val), part_wav)
                stitch_items.append(("wav", part_wav))
            else:
                stitch_items.append(("pause", float(val)))
        _stitch_wav_chunks(stitch_items, out_wav)
    return used_engine


def resolve_or_synthesize_track(
    item_id: str,
    text: str,
    voice: str,
    speed: float,
    audio_ref: str,
    audio_dir: Path,
    tts_engine: str,
    prev_entry: Dict[str, Any],
    force: bool,
    dry_run: bool,
) -> Tuple[str, float, str, str]:
    """
    Returns (rel_audio_path, duration_sec, used_engine, content_hash).
    Handles pre-recorded audio_ref, cached TTS, live TTS, and dry-run estimation.
    """
    if audio_ref:
        ref_path = resolve_local_path(audio_ref)
        if not ref_path.exists():
            raise FileNotFoundError(f"'{item_id}' audio_ref not found: {ref_path}")
        dur = round(probe_audio_duration(ref_path), 3)
        try:
            rel = str(ref_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            rel = str(ref_path)
        digest = hashlib.sha256(ref_path.read_bytes()).hexdigest()[:16]
        return rel, dur, "audio_ref", digest

    wav_path = audio_dir / f"{item_id}.wav"
    rel_wav = str(wav_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    d_hash = dialogue_hash(text, voice, tts_engine, speed)

    if dry_run:
        if wav_path.exists():
            dur = round(probe_audio_duration(wav_path), 3)
            return rel_wav, dur, "existing-wav", d_hash
        dur = estimate_dialogue_duration(text, speed=speed)
        return rel_wav, dur, "estimated", d_hash

    if not force and wav_path.exists() and prev_entry.get("hash") == d_hash:
        dur = round(probe_audio_duration(wav_path), 3)
        return rel_wav, dur, prev_entry.get("tts_engine", tts_engine) + "/cache", d_hash

    used = synthesize_audio(text, voice, wav_path, tts_engine, speed=speed)
    dur = round(probe_audio_duration(wav_path), 3)
    return rel_wav, dur, used, d_hash


def allocate_segment_visual_durations(visuals: List[Dict[str, Any]], total_sec: float) -> List[float]:
    """
    Distribute segment narration duration across its visuals.
    Uses explicit 'duration_sec' when provided on some/all visuals, or proportional 'weight'.
    """
    if not visuals:
        return []
    weights = [max(0.1, float(v.get("weight", v.get("duration_sec", 1.0)))) for v in visuals]
    w_sum = sum(weights)
    return [round(total_sec * (w / w_sum), 3) for w in weights]


def main() -> None:
    parser = argparse.ArgumentParser(description="Local ($0) English TTS & Dynamic Frame Planner (v2.5)")
    parser.add_argument("--episode", required=True, help="Path to episode JSON")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"), help="Path to config.yaml")
    parser.add_argument(
        "--engine",
        choices=["auto", "kokoro", "edge_tts"],
        default="auto",
        help="Local TTS engine (default: auto -> kokoro then edge_tts)",
    )
    parser.add_argument("--pad-sec", type=float, default=None, help="Tail padding seconds added to speech")
    parser.add_argument("--force", action="store_true", help="Regenerate WAV even if cached hash matches")
    parser.add_argument("--dry-run", action="store_true", help="Estimate durations & verify frame math without synthesizing")
    args = parser.parse_args()

    ep_path = Path(args.episode)
    if not ep_path.exists():
        sys.exit(f"Episode file not found: {ep_path}")

    episode = json.loads(ep_path.read_text(encoding="utf-8"))
    ep_id = episode["episode_id"]
    fps = int(episode.get("fps", 24))
    ep_engine = episode.get("engine", "wan22")
    pad_sec = args.pad_sec if args.pad_sec is not None else load_audio_pad_from_config(Path(args.config), 0.40)

    out_root = PROJECT_ROOT / "outputs" / ep_id
    audio_dir = out_root / "audio"
    manifest_path = out_root / "audio_manifest.json"

    prev_data: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            prev_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            prev_data = {}
    prev_shots = prev_data.get("shots", {})
    prev_segments = prev_data.get("segments", {})

    manifest_shots: Dict[str, Any] = {}
    manifest_segments: Dict[str, Any] = {}
    warnings: List[str] = []

    is_documentary = bool(episode.get("segments"))
    fmt_label = "segments/documentary" if is_documentary else "shots"
    print(f"=== Local Audio & Frame Planner v2.5 ($0) | episode={ep_id} | format={fmt_label} | fps={fps} | pad={pad_sec:.2f}s ===")

    # ---- MODE A: SEGMENT-BASED DOCUMENTARY (continuous narration across multi-clip B-roll) ----
    if is_documentary:
        for seg in episode.get("segments", []):
            seg_id = seg["id"]
            raw_text = (seg.get("narration") or seg.get("dialogue") or "").strip()
            text = strip_pause_markers(raw_text)
            explicit_tts = (seg.get("tts_text") or "").strip()
            if explicit_tts:
                spoken_text = explicit_tts
            elif _RE_PAUSE_TAG.search(raw_text):
                # Keep pause markers intact for synthesize_audio while normalizing speech chunks
                spoken_text = raw_text
            else:
                spoken_text = normalize_tts_text(raw_text)
            voice = seg.get("voice", episode.get("default_voice", "bm_george"))
            speed = float(seg.get("speed", episode.get("narration_speed", 0.95)))
            audio_ref = (seg.get("audio_ref") or "").strip()
            visuals = seg.get("visuals", [])
            seg_pad = float(seg.get("pad_sec", pad_sec)) + float(seg.get("tail_silence_sec", 0.0))

            if not visuals:
                sys.exit(f"ERROR: segment '{seg_id}' has no 'visuals'.")

            if text or spoken_text or audio_ref:
                rel_wav, dur, used_src, d_hash = resolve_or_synthesize_track(
                    seg_id, spoken_text, voice, speed, audio_ref, audio_dir,
                    args.engine, prev_segments.get(seg_id, {}), args.force, args.dry_run,
                )
                seg_total = round(dur + seg_pad, 3)
                print(
                    f"\n  [SEGMENT {seg_id}] ({used_src}) voice={voice} speed={speed:.2f} | "
                    f"audio={dur:.2f}s (+{seg_pad:.2f}s pad = {seg_total:.2f}s) across {len(visuals)} visual(s)"
                )
                if spoken_text and spoken_text != text:
                    tag = "TTS-OVERRIDE" if explicit_tts else ("TTS-PAUSE" if _RE_PAUSE_TAG.search(raw_text) else "TTS-NORM")
                    print(f"    [{tag}] '{text}' -> '{spoken_text}'")
            else:
                rel_wav, dur, used_src, d_hash = "", 0.0, "silent", ""
                seg_total = round(sum(float(v.get("duration_sec", 4.0)) for v in visuals), 3)
                print(f"\n  [SEGMENT {seg_id}] (silent B-roll) total={seg_total:.2f}s across {len(visuals)} visual(s)")

            alloc_durs = allocate_segment_visual_durations(visuals, seg_total)
            seg_visual_ids: List[str] = []

            for vis, target_dur in zip(visuals, alloc_durs):
                vid = vis["id"]
                mode = vis.get("mode", "t2v")
                vis_engine = engine_for_mode(mode, ep_engine)
                vis_fps = fps_for_mode(mode, fps)
                raw_frames = align_frames(target_dur, vis_fps, vis_engine, pad_sec=0.0)
                frames, was_clamped = clamp_video_frames(raw_frames, mode, vis_engine)
                if was_clamped:
                    warnings.append(
                        f"Visual '{vid}' ({mode}) in segment '{seg_id}' needed {target_dur:.2f}s ({raw_frames}f) "
                        f"> safe {vis_engine} cap ({frames}f = {frames/vis_fps:.2f}s). Clamped to {frames}f "
                        f"(assemble_video.py will gently slow-mo/hold, or add 1 more B-roll visual to '{seg_id}')."
                    )
                clamp_tag = f" [CLAMPED from {raw_frames}f -> {frames}f]" if was_clamped else ""
                print(
                    f"    -> {vid} ({mode}/{vis_engine}): target={target_dur:.2f}s -> {frames}f "
                    f"({frames/vis_fps:.2f}s @ {vis_fps}fps){clamp_tag}"
                )
                seg_visual_ids.append(vid)
                manifest_shots[vid] = {
                    "segment_id": seg_id,
                    "mode": mode,
                    "engine": vis_engine,
                    "fps": vis_fps,
                    "target_duration_sec": target_dur,
                    "frames": frames,
                    "clamped": was_clamped,
                }

            seg_entry: Dict[str, Any] = {
                "narration": text,
                "voice": voice,
                "speed": speed,
                "tts_engine": used_src,
                "hash": d_hash,
                "audio_path": rel_wav,
                "duration_sec": dur,
                "padded_sec": seg_total,
                "visual_ids": seg_visual_ids,
            }
            if spoken_text and spoken_text != text:
                seg_entry["tts_text"] = spoken_text
            manifest_segments[seg_id] = seg_entry

    # ---- MODE B: SHOT-BASED (cartoon series OR short-narration shots) ----
    else:
        for shot in episode.get("shots", []):
            sid = shot["id"]
            mode = shot.get("mode", "t2v")
            shot_engine = engine_for_mode(mode, ep_engine)
            shot_fps = fps_for_mode(mode, fps)
            text = (shot.get("narration") or shot.get("dialogue") or "").strip()
            explicit_tts = (shot.get("tts_text") or "").strip()
            spoken_text = explicit_tts if explicit_tts else normalize_tts_text(text)
            voice = shot.get("voice", episode.get("default_voice", "am_michael"))
            speed = float(shot.get("speed", episode.get("narration_speed", 1.0)))
            audio_ref = (shot.get("audio_ref") or "").strip()

            if mode == "s2v" and not (text or spoken_text or audio_ref):
                sys.exit(f"ERROR: shot '{sid}' has mode='s2v' but missing 'dialogue'/'narration' or 'audio_ref'.")

            if text or spoken_text or audio_ref:
                rel_wav, dur, used_src, d_hash = resolve_or_synthesize_track(
                    sid, spoken_text, voice, speed, audio_ref, audio_dir,
                    args.engine, prev_shots.get(sid, {}), args.force, args.dry_run,
                )
                raw_frames = align_frames(dur, shot_fps, shot_engine, pad_sec)
                frames, was_clamped = clamp_video_frames(raw_frames, mode, shot_engine)
                if was_clamped:
                    warnings.append(
                        f"Shot '{sid}' ({mode}) narration is {dur:.2f}s ({raw_frames}f) > safe {shot_engine} cap "
                        f"({frames}f = {frames/shot_fps:.2f}s). Clamped to {frames}f; for long narration (>5s) use 'segments' format."
                    )
                wan_f = align_frames(dur, shot_fps, "wan22", pad_sec)
                ltx_f = align_frames(dur, fps, "ltx25", pad_sec)
                clamp_tag = f" [CLAMPED from {raw_frames}f]" if was_clamped else ""
                print(
                    f"  [AUDIO/{used_src:14s}] {sid} ({mode}/{shot_engine}): "
                    f"dur={dur:.2f}s (+{pad_sec:.2f}s) -> {frames}f{clamp_tag} "
                    f"(wan 4k+1={wan_f}, ltx 8k+1={ltx_f}) | voice={voice}"
                )
                if spoken_text and spoken_text != text:
                    tag = "TTS-OVERRIDE" if explicit_tts else "TTS-NORM"
                    print(f"    [{tag}] '{text}' -> '{spoken_text}'")
                shot_entry: Dict[str, Any] = {
                    "mode": mode,
                    "engine": shot_engine,
                    "fps": shot_fps,
                    "tts_engine": used_src,
                    "voice": voice,
                    "speed": speed,
                    "dialogue": text,
                    "hash": d_hash,
                    "audio_path": rel_wav,
                    "duration_sec": dur,
                    "padded_sec": round(dur + pad_sec, 3),
                    "target_duration_sec": round(dur + pad_sec, 3),
                    "frames": frames,
                    "clamped": was_clamped,
                }
                if spoken_text and spoken_text != text:
                    shot_entry["tts_text"] = spoken_text
                manifest_shots[sid] = shot_entry
            else:
                dur = float(shot.get("duration_sec", 4.0))
                raw_frames = align_frames(dur, shot_fps, shot_engine, pad_sec=0.0)
                frames, was_clamped = clamp_video_frames(raw_frames, mode, shot_engine)
                print(
                    f"  [SILENT/AMBIENT      ] {sid} ({mode}/{shot_engine}): "
                    f"target={dur:.2f}s -> {frames}f ({frames / shot_fps:.2f}s @ {shot_fps}fps)"
                )
                manifest_shots[sid] = {
                    "mode": mode,
                    "engine": shot_engine,
                    "fps": shot_fps,
                    "duration_sec": dur,
                    "padded_sec": dur,
                    "target_duration_sec": dur,
                    "frames": frames,
                    "clamped": was_clamped,
                }

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  WARN: {w}")

    if args.dry_run:
        print("\n[DRY RUN] No WAV files or audio_manifest.json written.")
        return

    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "episode_id": ep_id,
        "format": fmt_label,
        "fps": fps,
        "engine": ep_engine,
        "pad_sec": pad_sec,
        "segments": manifest_segments,
        "shots": manifest_shots,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved local audio manifest: {manifest_path}")
    print("Tip: Listen to outputs/<episode_id>/audio/*.wav before renting a Vast.ai GPU!")


if __name__ == "__main__":
    main()
