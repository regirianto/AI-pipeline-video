#!/usr/bin/env python3
"""
Local FFmpeg Video Assembler & Documentary Mastering Engine ($0 cost, v2.5).

Supports BOTH episode formats:
  - Shot-based ("shots"): Cartoon series / short-narration clips (t2v, i2v, s2v, kenburns, stock).
  - Segment-based ("segments"): Documentary continuous narration flowing across multi-clip B-roll.

Features:
  - Supersampled Ken Burns renderer (zoom_in, zoom_out, pan_left, pan_right) at $0 GPU cost.
  - Local stock video integration (mode="stock", video_ref) with auto loop/trim.
  - Automatic muxing of local ($0) narration WAVs onto silent T2V/I2V/KenBurns/Stock visuals.
  - Continuous narration audio-across-cuts per documentary segment (zero choppy pauses).
  - Audio ducking (sidechaincompress) so BGM dips cleanly under narrator voice.
  - YouTube loudness normalization (loudnorm -14 LUFS, TP -1.5 dBTP).
  - Phrase-chunked English .srt subtitles (max ~9 words/cue) timed to exact ffprobe durations.

Usage:
  python scripts/assemble_video.py --episode episodes/doc01_deep_ocean_template.json --clips-dir outputs/doc01_deep_ocean_template --out outputs/doc01_final.mp4
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent


def run_ffmpeg(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed (code {proc.returncode}):\n{proc.stderr[-1200:]}")


def has_audio_stream(video_path: Path) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    return bool(proc.stdout.strip())


def probe_duration(media_path: Path, fallback: float = 4.0) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return fallback
    proc = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            val = float(proc.stdout.strip())
            if val > 0:
                return val
        except ValueError:
            pass
    return fallback


def resolve_optional_path(raw: str, extra_roots: Optional[List[Path]] = None) -> Optional[Path]:
    raw = (raw or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.exists() else None
    for base in [ROOT] + (extra_roots or []):
        cand = base / p
        if cand.exists():
            return cand
    return None


def resolve_keyframe_image(item: dict, clips_dir: Path, manifest_shots: dict) -> Path:
    if item.get("image_ref"):
        p = resolve_optional_path(item["image_ref"], [clips_dir])
        if p:
            return p
        raise FileNotFoundError(f"Visual '{item['id']}' image_ref not found: {item['image_ref']}")

    m_file = (manifest_shots.get(item["id"]) or {}).get("keyframe_file")
    if m_file:
        p = resolve_optional_path(m_file, [clips_dir])
        if p:
            return p

    for cand in (
        clips_dir / "keyframes" / f"{item['id']}_keyframe.png",
        clips_dir / "keyframes" / f"{item['id']}_keyframe.jpg",
        clips_dir / f"{item['id']}_keyframe.png",
    ):
        if cand.exists():
            return cand

    raise FileNotFoundError(
        f"Visual '{item['id']}' (mode='kenburns') missing keyframe image in {clips_dir / 'keyframes'}. "
        f"Run --stage keyframes or set 'image_ref'."
    )


def render_kenburns(
    ffmpeg: str,
    image_path: Path,
    out_mp4: Path,
    duration_sec: float,
    width: int,
    height: int,
    fps: int,
    motion: str = "zoom_in",
) -> None:
    """
    Render sub-pixel smooth supersampled Ken Burns camera motion from a still image ($0 GPU).
    Uses 2.5x-3x Lanczos supersampling + cosine ease-in-out curve + 1.5x intermediate zoompan
    downscaled via Lanczos to eliminate integer-pixel jitter on slow documentary pans.
    Supported motions: zoom_in, zoom_out, pan_left, pan_right, drift_up, drift_down, pan_right_zoom_in.
    """
    n_frames = max(12, int(round(max(0.5, duration_sec) * fps)))
    max_dim = max(width, height)
    if max_dim >= 1920:
        # 1.5x supersample capped cleanly so 1080p/1440p Ken Burns stays smooth & fast on CPU
        ss_mult = min(1.5, 2880.0 / float(max_dim))
        mid_mult = 1.0
    elif max_dim >= 1600:
        ss_mult = 1.75
        mid_mult = 1.0
    else:
        ss_mult = 2.5
        mid_mult = 1.25
    up_w = int(round(width * ss_mult / 2.0)) * 2
    up_h = int(round(height * ss_mult / 2.0)) * 2
    mid_w = int(round(width * mid_mult / 2.0)) * 2
    mid_h = int(round(height * mid_mult / 2.0)) * 2

    # Continuous-momentum documentary curve: non-zero velocity at frame 0 (eliminates frozen-PNG stall after cuts)
    t_norm = f"(on/{n_frames})"
    p_expr = f"(0.35*{t_norm}+0.65*sin(1.5707963*{t_norm}))"

    if motion == "zoom_out":
        z_expr = f"1.14-0.14*{p_expr}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left":
        z_expr = "1.14"
        x_expr = f"(iw-iw/zoom)*(1-{p_expr})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_right":
        z_expr = "1.14"
        x_expr = f"(iw-iw/zoom)*{p_expr}"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "drift_up":
        z_expr = "1.14"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*(1-{p_expr})"
    elif motion == "drift_down":
        z_expr = "1.14"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*{p_expr}"
    elif motion == "pan_right_zoom_in":
        z_expr = f"1.04+0.12*{p_expr}"
        x_expr = f"(iw-iw/zoom)*{p_expr}"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left_zoom_in":
        z_expr = f"1.04+0.12*{p_expr}"
        x_expr = f"(iw-iw/zoom)*(1-{p_expr})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_right_zoom_out":
        z_expr = f"1.16-0.12*{p_expr}"
        x_expr = f"(iw-iw/zoom)*{p_expr}"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "drift_up_zoom_in":
        z_expr = f"1.04+0.12*{p_expr}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*(1-{p_expr})"
    elif motion == "push_fast":
        z_expr = f"1.0+0.20*{p_expr}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    else:  # zoom_in (default)
        z_expr = f"1.0+0.14*{p_expr}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    vf = (
        f"scale={up_w}:{up_h}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={n_frames}:s={mid_w}x{mid_h}:fps={fps},"
        f"scale={width}:{height}:flags=lanczos,"
        f"format=yuv420p"
    )
    run_ffmpeg([
        ffmpeg, "-y", "-i", str(image_path),
        "-vf", vf,
        "-frames:v", str(n_frames),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15",
        "-an",
        str(out_mp4),
    ])


def prepare_video_only_visual(
    ffmpeg: str,
    item: dict,
    clips_dir: Path,
    out_mp4: Path,
    target_dur: float,
    width: int,
    height: int,
    fps: int,
    manifest_shots: dict,
) -> Path:
    """Normalize a single visual (t2v, i2v, s2v, ltx25_av, kenburns, stock) to uniform video-only MP4."""
    sid = item["id"]
    mode = item.get("mode", "t2v")
    vf_scale = (
        f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},format=yuv420p"
    )

    if mode == "kenburns":
        img_path = resolve_keyframe_image(item, clips_dir, manifest_shots)
        render_kenburns(
            ffmpeg, img_path, out_mp4, target_dur, width, height, fps,
            motion=item.get("motion", "zoom_in"),
        )
        return out_mp4

    if mode == "graphic":
        scripts_dir = Path(__file__).resolve().parent
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import render_infographics

        bg_img = resolve_optional_path(item.get("image_ref", ""), [clips_dir]) if item.get("image_ref") else None
        graphic_cfg = item.get("graphic") or {}
        render_infographics.render_graphic_clip(
            ffmpeg, graphic_cfg, out_mp4, target_dur, width, height, fps=fps, bg_image_path=bg_img,
        )
        return out_mp4

    if mode == "stock":
        src = resolve_optional_path(item.get("video_ref", ""), [clips_dir])
        if not src:
            raise FileNotFoundError(f"Visual '{sid}' (mode='stock') video_ref not found: {item.get('video_ref')}")
        src_dur = probe_duration(src, fallback=target_dur)
        cmd = [ffmpeg, "-y"]
        if src_dur + 0.05 < target_dur:
            cmd.extend(["-stream_loop", "-1"])
        cmd.extend([
            "-i", str(src),
            "-t", f"{target_dur:.3f}",
            "-vf", vf_scale,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15",
            "-an",
            str(out_mp4),
        ])
        run_ffmpeg(cmd)
        return out_mp4

    clip = clips_dir / f"{sid}.mp4"
    if not clip.exists():
        raise FileNotFoundError(f"Missing clip for visual '{sid}': {clip}")

    clip_vf = vf_scale
    if max(int(width), int(height)) > 1280:
        clip_vf = (
            f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},unsharp=5:5:0.35:5:5:0.0,fps={fps},format=yuv420p"
        )
    run_ffmpeg([
        ffmpeg, "-y", "-i", str(clip),
        "-vf", clip_vf,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15",
        "-an",
        str(out_mp4),
    ])
    return out_mp4


def concat_video_clips(
    ffmpeg: str,
    clips: List[Path],
    out_mp4: Path,
    tmp_dir: Path,
    fps: int,
    crossfade_sec: float = 0.0,
) -> List[float]:
    """Concatenate uniform video-only clips, returning exact start timestamp (sec) of each clip."""
    durs = [probe_duration(c, 3.0) for c in clips]
    if len(clips) == 1:
        shutil.copy2(clips[0], out_mp4)
        return [0.0]

    use_xfade = crossfade_sec > 0.01 and all(d > (crossfade_sec * 2.2) for d in durs)

    if not use_xfade:
        concat_txt = tmp_dir / f"concat_{out_mp4.stem}.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in clips), encoding="utf-8")
        run_ffmpeg([
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c:v", "copy", str(out_mp4),
        ])
        starts: List[float] = []
        acc = 0.0
        for d in durs:
            starts.append(acc)
            acc += d
        return starts

    cmd = [ffmpeg, "-y"]
    for c in clips:
        cmd.extend(["-i", str(c)])

    filters = []
    prev_label = "[0:v]"
    acc_dur = durs[0]
    starts = [0.0]
    for i in range(1, len(clips)):
        offset = max(0.0, acc_dur - crossfade_sec)
        starts.append(offset)
        out_label = f"[vxf{i}]" if i < len(clips) - 1 else "[vout]"
        filters.append(
            f"{prev_label}[{i}:v]xfade=transition=fade:duration={crossfade_sec:.3f}:offset={offset:.3f}{out_label}"
        )
        prev_label = out_label
        acc_dur = offset + durs[i]

    cmd.extend([
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-r", str(fps),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ])
    run_ffmpeg(cmd)
    return starts


def compute_crossfade_timeline(durations: List[float], crossfade_sec: float) -> Tuple[float, List[float], float]:
    """
    Compute exact (effective_fade_sec, unit_starts, total_duration) for chained xfade/acrossfade.
    Safely clamps fade duration so short clips never create negative offsets.
    """
    if not durations:
        return 0.0, [], 0.0
    if len(durations) == 1 or crossfade_sec <= 0.01:
        starts: List[float] = []
        acc = 0.0
        for d in durations:
            starts.append(round(acc, 4))
            acc += float(d)
        return 0.0, starts, round(acc, 4)

    min_d = min(float(d) for d in durations)
    eff = round(min(float(crossfade_sec), max(0.0, min_d * 0.35)), 4)
    if eff <= 0.01:
        return compute_crossfade_timeline(durations, 0.0)

    starts = [0.0]
    acc = float(durations[0])
    for i in range(1, len(durations)):
        offset = max(0.0, acc - eff)
        starts.append(round(offset, 4))
        acc = offset + float(durations[i])
    return eff, starts, round(acc, 4)


def concat_av_units_with_crossfade(
    ffmpeg: str,
    units: List[Path],
    durations: List[float],
    out_mp4: Path,
    tmp_dir: Path,
    fps: int,
    crossfade_sec: float = 0.0,
) -> Tuple[List[float], float, float]:
    """
    Concatenate uniform A/V segment units. Uses zero-reencode concat when crossfade_sec <= 0.01,
    or synchronized video xfade + audio acrossfade via -filter_complex_script (scales to 100+ segments).
    Returns (unit_starts, total_duration, effective_fade_sec).
    """
    eff, starts, total_dur = compute_crossfade_timeline(durations, crossfade_sec)
    if eff <= 0.01 or len(units) <= 1:
        concat_txt = tmp_dir / "master_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in units), encoding="utf-8")
        run_ffmpeg([
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy", str(out_mp4),
        ])
        return starts, total_dur, 0.0

    cmd = [ffmpeg, "-y"]
    for u in units:
        cmd.extend(["-i", str(u)])

    v_filters: List[str] = []
    a_filters: List[str] = []
    prev_v = "[0:v]"
    prev_a = "[0:a]"
    for i in range(1, len(units)):
        offset = starts[i]
        out_v = f"[vxf{i}]" if i < len(units) - 1 else "[vout]"
        out_a = f"[axf{i}]" if i < len(units) - 1 else "[aout]"
        v_filters.append(
            f"{prev_v}[{i}:v]xfade=transition=fade:duration={eff:.4f}:offset={offset:.4f}{out_v}"
        )
        a_filters.append(
            f"{prev_a}[{i}:a]acrossfade=d={eff:.4f}:c1=tri:c2=tri{out_a}"
        )
        prev_v = out_v
        prev_a = out_a

    filter_str = ";".join(v_filters + a_filters)
    if len(filter_str) > 20000:
        script_path = tmp_dir / "segment_xfade_filter.txt"
        script_path.write_text(filter_str, encoding="utf-8")
        cmd.extend(["-/filter_complex", str(script_path)])
    else:
        cmd.extend(["-filter_complex", filter_str])
    cmd.extend([
        "-map", "[vout]", "-map", "[aout]",
        "-r", str(fps),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
        str(out_mp4),
    ])
    run_ffmpeg(cmd)
    actual_dur = probe_duration(out_mp4, fallback=total_dur)
    return starts, actual_dur, eff


def escape_drawtext(text: str) -> str:
    # FFmpeg drawtext=text='...' cannot backslash-escape ASCII single quotes inside single quotes;
    # converting ASCII apostrophe to typographic right single quote (U+2019) renders cleanly without breaking the filtergraph.
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\u2019")
        .replace("%", "\\%")
    )


def sanitize_overlay_title(title: str) -> str:
    """Remove AI-style em/en-dashes from on-screen chapter banners (Opsi 1)."""
    clean = (title or "").strip()
    if not clean:
        return ""
    clean = re.sub(r"\s*[—–]\s*", ": ", clean)
    clean = re.sub(r"\s+-\s+", ": ", clean)
    clean = re.sub(r":\s*:", ":", clean)
    return clean


def parse_output_resolution(spec: Any, base_w: int, base_h: int) -> Tuple[int, int]:
    """
    Resolve output mastering resolution from episode JSON or CLI string:
      - None / "" -> (base_w, base_h)
      - [W, H] -> (int(W), int(H))
      - "1080p" / "1440p" / "720p" -> orientation-aware standard YouTube resolution
      - "1920x1080" -> (1920, 1080)
    """
    bw, bh = int(base_w), int(base_h)
    if not spec:
        return bw, bh
    is_portrait = bh > bw
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return max(320, int(spec[0])), max(320, int(spec[1]))
    s = str(spec).strip().lower()
    presets = {
        "720p": (720, 1280) if is_portrait else (1280, 720),
        "1080p": (1080, 1920) if is_portrait else (1920, 1080),
        "1440p": (1440, 2560) if is_portrait else (2560, 1440),
        "2k": (1440, 2560) if is_portrait else (2560, 1440),
    }
    if s in presets:
        return presets[s]
    m = re.match(r"^(\d{3,4})\s*[xX]\s*(\d{3,4})$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    return bw, bh


def build_voice_polish_filter(preset: Any) -> str:
    """
    Return FFmpeg audio filter chain for broadcast documentary voiceover polish ($0 local):
      - highpass=75Hz: removes low-end rumble
      - +1.5dB @ 160Hz: subtle narrator chest warmth
      - +1.5dB @ 3.2kHz: consonant clarity for 55+ viewers & TV speakers
      - gentle 2.5:1 compressor + safety limiter: smooth, non-fatiguing 9-minute loudness
    """
    if not preset:
        return ""
    key = "documentary" if preset is True else str(preset).strip().lower()
    if key in ("none", "off", "false", "0"):
        return ""
    if key in ("documentary", "broadcast", "warm", "true", "1"):
        return (
            "highpass=f=75,"
            "equalizer=f=160:width_type=o:width=1.2:g=1.5,"
            "equalizer=f=3200:width_type=o:width=1.0:g=1.5,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=120:makeup=1.5,"
            "alimiter=limit=0.95"
        )
    return ""


def maybe_overlay_chapter_title(
    ffmpeg: str,
    in_mp4: Path,
    out_mp4: Path,
    title: str,
    fps: int,
    is_portrait: bool = False,
    persistent: bool = False,
    banner_style: str = "default",
    res_scale: float = 1.0,
) -> Path:
    """Optionally draw a documentary chapter title banner (timed or persistent across clip)."""
    title = sanitize_overlay_title(title)
    if not title:
        return in_mp4

    font_opt = ""
    for font_cand in (
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if font_cand.exists():
            escaped_font = str(font_cand).replace("\\", "/").replace(":", "\\:")
            font_opt = f":fontfile='{escaped_font}'"
            break

    lines = [ln.strip() for ln in title.splitlines() if ln.strip()]
    if not lines:
        return in_mp4


    sc = max(0.75, float(res_scale))
    if is_portrait:
        enable_opt = "" if persistent else ":enable='between(t,0.15,3.8)'"
        if banner_style == "uncharted_time":
            # Refined gold/off-white (#E8DFC8), wide tracking, top safe zone (~11% height)
            box_h = int(round((56 if len(lines) == 1 else (36 * len(lines) + 22)) * sc))
            fsize = int(round((24 if len(lines) == 1 else 22) * sc))
            y_box = int(round(205 * sc))
            x_pad = int(round(64 * sc))
            parts = [f"drawbox=x={x_pad}:y={y_box}:w=iw-{x_pad * 2}:h={box_h}:color=black@0.46:t=fill{enable_opt}"]
            for li, ln in enumerate(lines):
                tracked = " ".join(list(ln.upper())) if len(ln) <= 28 else ln.upper()
                y_pos = y_box + int(round((16 + li * 34) * sc))
                parts.append(
                    f"drawtext=text='{escape_drawtext(tracked)}'{font_opt}:fontcolor=#E8DFC8:fontsize={fsize}:"
                    f"shadowcolor=black@0.75:shadowx=2:shadowy=2:"
                    f"x=(w-text_w)/2:y={y_pos}{enable_opt}"
                )
        else:
            box_h = int(round((68 if len(lines) == 1 else (40 * len(lines) + 28)) * sc))
            fsize = int(round((30 if len(lines) == 1 else 28) * sc))
            x_pad = int(round(32 * sc))
            y_box = int(round(110 * sc))
            parts = [f"drawbox=x={x_pad}:y={y_box}:w=iw-{x_pad * 2}:h={box_h}:color=black@0.54:t=fill{enable_opt}"]
            for li, ln in enumerate(lines):
                y_pos = int(round((128 + li * 40) * sc))
                parts.append(
                    f"drawtext=text='{escape_drawtext(ln)}'{font_opt}:fontcolor=white:fontsize={fsize}:"
                    f"x=(w-text_w)/2:y={y_pos}{enable_opt}"
                )
        vf = ",".join(parts)
    else:
        enable_opt = "" if persistent else ":enable='between(t,0.3,3.5)'"
        box_h = int(round((64 if len(lines) == 1 else (36 * len(lines) + 24)) * sc))
        x_pad = int(round(40 * sc))
        fsize = int(round(28 * sc))
        y_off = int(round(46 * sc))
        parts = [f"drawbox=x={x_pad}:y=ih-{box_h + y_off}:w=iw-{x_pad * 2}:h={box_h}:color=black@0.48:t=fill{enable_opt}"]
        for li, ln in enumerate(lines):
            y_pos = int(round((box_h + 28 * sc) - li * 36 * sc))
            parts.append(
                f"drawtext=text='{escape_drawtext(ln)}'{font_opt}:fontcolor=white:fontsize={fsize}:"
                f"x={int(round(64 * sc))}:y=ih-{y_pos}{enable_opt}"
            )
        vf = ",".join(parts)
    try:
        run_ffmpeg([
            ffmpeg, "-y", "-i", str(in_mp4),
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "15", "-pix_fmt", "yuv420p",
            "-an",
            str(out_mp4),
        ])
        return out_mp4
    except RuntimeError:
        # Fallback cleanly if ffmpeg build lacks libfreetype/drawtext
        return in_mp4


def render_callout_card_png(
    callout: Any,
    out_png: Path,
    video_w: int,
    video_h: int,
) -> Optional[Path]:
    """Render a sleek Calm-Space documentary telemetry/stat card to transparent RGBA PNG."""
    from PIL import Image, ImageDraw, ImageFont

    if not callout:
        return None
    if isinstance(callout, str):
        parts = [p.strip() for p in callout.split("|") if p.strip()]
        cfg: Dict[str, Any] = {
            "kicker": parts[0] if len(parts) >= 2 else "",
            "value": parts[1] if len(parts) >= 2 else parts[0],
            "subtitle": parts[2] if len(parts) >= 3 else "",
        }
    elif isinstance(callout, dict):
        cfg = callout
    else:
        return None

    kicker = sanitize_overlay_title(str(cfg.get("kicker") or "")).upper()
    value = sanitize_overlay_title(str(cfg.get("value") or ""))
    subtitle = sanitize_overlay_title(str(cfg.get("subtitle") or ""))
    if not (kicker or value or subtitle):
        return None

    is_portrait = int(video_h) > int(video_w)
    scale = (int(video_w) / 720.0) * 0.85 if is_portrait else (int(video_w) / 1280.0)

    def _load_font(size: int, bold: bool = True):
        cands = (
            ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
            if bold
            else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        )
        for fp in cands:
            if Path(fp).exists():
                return ImageFont.truetype(fp, size)
        return ImageFont.load_default()

    f_kicker = _load_font(int(20 * scale), bold=True)
    f_value = _load_font(int(36 * scale), bold=True)
    f_sub = _load_font(int(22 * scale), bold=False)

    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dummy)
    lines_spec = []
    if kicker:
        lines_spec.append(("kicker", kicker, f_kicker, (232, 223, 200, 235)))  # Warm champagne gold
    if value:
        lines_spec.append(("value", value, f_value, (255, 255, 255, 255)))
    if subtitle:
        lines_spec.append(("subtitle", subtitle, f_sub, (205, 214, 226, 235)))

    max_tw = 0
    total_th = 0
    measured = []
    for kind, txt, fnt, col in lines_spec:
        bbox = dd.textbbox((0, 0), txt, font=fnt)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        max_tw = max(max_tw, tw)
        measured.append((kind, txt, fnt, col, tw, th))
        total_th += th + int(10 * scale)

    pad_x = int(28 * scale)
    pad_y = int(20 * scale)
    accent_w = int(6 * scale)
    card_w = min(int(video_w * 0.84), max_tw + pad_x * 2 + accent_w + 10)
    card_h = total_th + pad_y * 2 - int(6 * scale)

    img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Translucent dark obsidian documentary panel with crisp hairline border + warm gold accent bar
    draw.rounded_rectangle(
        [0, 0, card_w - 1, card_h - 1],
        radius=int(10 * scale),
        fill=(10, 14, 20, 204),
        outline=(232, 223, 200, 90),
        width=2,
    )
    draw.rectangle(
        [0, int(8 * scale), accent_w, card_h - int(8 * scale)],
        fill=(232, 223, 200, 245),
    )

    cy = pad_y
    tx = accent_w + pad_x
    for _, txt, fnt, col, _, th in measured:
        draw.text((tx, cy), txt, font=fnt, fill=col)
        cy += th + int(10 * scale)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def maybe_overlay_callout_card(
    ffmpeg: str,
    in_mp4: Path,
    out_mp4: Path,
    callout: Any,
    width: int,
    height: int,
    fps: int,
    tmp_dir: Path,
) -> Path:
    """Composite a documentary stat/telemetry callout card with smooth fade-in/out."""
    if not callout:
        return in_mp4
    card_png = tmp_dir / f"{out_mp4.stem}_callout.png"
    rendered = render_callout_card_png(callout, card_png, width, height)
    if not rendered:
        return in_mp4

    cfg = callout if isinstance(callout, dict) else {}
    clip_dur = probe_duration(in_mp4, fallback=5.0)
    start_sec = float(cfg.get("start_sec", 0.35))
    dur_sec = float(cfg.get("duration_sec", min(4.2, max(1.8, clip_dur - start_sec - 0.35))))
    end_sec = min(clip_dur - 0.1, start_sec + dur_sec)
    if end_sec <= start_sec + 0.5:
        start_sec = 0.15
        end_sec = max(start_sec + 0.8, clip_dur - 0.1)
    fade_d = min(0.35, (end_sec - start_sec) * 0.25)

    is_portrait = int(height) > int(width)
    pos = str(cfg.get("position") or ("top_center" if is_portrait else "bottom_left")).lower()
    if pos == "top_left":
        ox, oy = "56", "56"
    elif pos == "top_right":
        ox, oy = "W-w-56", "56"
    elif pos == "top_center":
        ox, oy = "(W-w)/2", "290" if is_portrait else "56"
    elif pos == "bottom_right":
        ox, oy = "W-w-56", "H-h-140" if not is_portrait else "H-h-520"
    else:  # bottom_left (clears bottom chapter title bar!)
        ox, oy = "56", "H-h-140" if not is_portrait else "H-h-520"

    fc = (
        f"[1:v]format=rgba,"
        f"fade=t=in:st={start_sec:.3f}:d={fade_d:.3f}:alpha=1,"
        f"fade=t=out:st={max(start_sec, end_sec - fade_d):.3f}:d={fade_d:.3f}:alpha=1[card];"
        f"[0:v][card]overlay=x={ox}:y={oy}:shortest=1:enable='between(t,{start_sec:.3f},{end_sec:.3f})'[vout]"
    )
    cmd = [
        ffmpeg, "-y",
        "-i", str(in_mp4),
        "-loop", "1", "-t", f"{clip_dur:.3f}", "-i", str(rendered),
        "-filter_complex", fc,
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-r", str(fps), "-pix_fmt", "yuv420p", "-an",
        str(out_mp4),
    ]
    try:
        run_ffmpeg(cmd)
        return out_mp4
    except Exception as exc:
        print(f"  [warn] callout card overlay failed ({exc}); keeping clean clip.")
        return in_mp4


def render_ai_disclosure_badge_png(
    label_text: str,
    out_png: Path,
    video_w: int,
    video_h: int,
) -> Optional[Path]:
    """Render a subtle YPP-compliant 'AI RECONSTRUCTION' corner transparency badge to RGBA PNG."""
    from PIL import Image, ImageDraw, ImageFont

    clean = sanitize_overlay_title(str(label_text or "")).upper().strip()
    if not clean:
        return None

    is_portrait = int(video_h) > int(video_w)
    scale = (int(video_w) / 1080.0) if is_portrait else (int(video_w) / 1280.0)
    scale = max(0.75, scale)

    font = None
    font_px = max(13, int(round((17 if is_portrait else 15) * scale)))
    for fp in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, font_px)
            break
    if font is None:
        font = ImageFont.load_default()

    tracked = " ".join(clean.split())
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dummy)
    bbox = dd.textbbox((0, 0), tracked, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    pad_x = max(10, int(round(14 * scale)))
    pad_y = max(6, int(round(7 * scale)))
    dot_d = max(5, int(round(6 * scale)))
    dot_gap = max(6, int(round(8 * scale)))

    badge_w = pad_x * 2 + dot_d + dot_gap + tw
    badge_h = pad_y * 2 + th

    img = Image.new("RGBA", (badge_w, badge_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, badge_w - 1, badge_h - 1],
        radius=max(4, int(round(6 * scale))),
        fill=(10, 14, 20, 156),
        outline=(232, 223, 200, 76),
        width=1,
    )
    dot_y = (badge_h - dot_d) // 2
    draw.ellipse(
        [pad_x, dot_y, pad_x + dot_d, dot_y + dot_d],
        fill=(232, 223, 200, 215),
    )
    tx = pad_x + dot_d + dot_gap
    ty = pad_y - bbox[1]
    draw.text((tx, ty), tracked, font=font, fill=(238, 241, 246, 218))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def maybe_overlay_ai_disclosure(
    ffmpeg: str,
    in_mp4: Path,
    out_mp4: Path,
    episode: Dict[str, Any],
    width: int,
    height: int,
    fps: int,
    tmp_dir: Path,
) -> Path:
    """Burn a subtle 2.75s 'AI RECONSTRUCTION' corner caption on the opening clip when disclosure is active."""
    if not bool(episode.get("altered_synthetic_disclosure", False)):
        return in_mp4
    if not bool(episode.get("ai_reconstruction_label", True)):
        return in_mp4

    label_text = str(episode.get("ai_reconstruction_text") or "AI RECONSTRUCTION").strip()
    badge_png = tmp_dir / f"{out_mp4.stem}_ai_disclosure.png"
    rendered = render_ai_disclosure_badge_png(label_text, badge_png, width, height)
    if not rendered:
        return in_mp4

    clip_dur = probe_duration(in_mp4, fallback=4.0)
    start_sec = 0.20
    end_sec = min(max(1.20, clip_dur - 0.15), 3.00)
    if end_sec <= start_sec + 0.40:
        return in_mp4
    fade_d = 0.28

    is_portrait = int(height) > int(width)
    res_sc = (int(height) / 1280.0) if is_portrait else (int(height) / 720.0)
    if is_portrait:
        # Sits cleanly above the uncharted_time chapter banner (y=205*sc) and below Shorts top bar
        ox = "(W-w)/2"
        oy = str(int(round(150 * max(0.75, res_sc))))
    else:
        margin_x = int(round(36 * max(0.75, res_sc)))
        margin_y = int(round(32 * max(0.75, res_sc)))
        ox = f"W-w-{margin_x}"
        oy = str(margin_y)

    fc = (
        f"[1:v]format=rgba,"
        f"fade=t=in:st={start_sec:.3f}:d={fade_d:.3f}:alpha=1,"
        f"fade=t=out:st={max(start_sec, end_sec - fade_d):.3f}:d={fade_d:.3f}:alpha=1[aibadge];"
        f"[0:v][aibadge]overlay=x={ox}:y={oy}:shortest=1:enable='between(t,{start_sec:.3f},{end_sec:.3f})'[vout]"
    )
    cmd = [
        ffmpeg, "-y",
        "-i", str(in_mp4),
        "-loop", "1", "-t", f"{clip_dur:.3f}", "-i", str(rendered),
        "-filter_complex", fc,
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-r", str(fps), "-pix_fmt", "yuv420p", "-an",
        str(out_mp4),
    ]
    try:
        run_ffmpeg(cmd)
        return out_mp4
    except Exception as exc:
        print(f"  [warn] AI disclosure badge overlay failed ({exc}); keeping clean clip.")
        return in_mp4


def render_related_cta_badge_png(
    label_text: str,
    out_png: Path,
    video_w: int,
    video_h: int,
) -> Optional[Path]:
    """Render a sleek silent Shorts funnel pointer pill above the YouTube Related Video tap zone."""
    from PIL import Image, ImageDraw, ImageFont

    clean = sanitize_overlay_title(str(label_text or "")).upper().strip()
    if not clean:
        return None

    is_portrait = int(video_h) > int(video_w)
    scale = max(0.75, (int(video_w) / 1080.0) if is_portrait else (int(video_w) / 1280.0))

    font = None
    font_px = max(14, int(round((20 if is_portrait else 17) * scale)))
    for fp in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, font_px)
            break
    if font is None:
        font = ImageFont.load_default()

    disp = f"▶  {clean}"
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dummy)
    bbox = dd.textbbox((0, 0), disp, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    pad_x = max(14, int(round(20 * scale)))
    pad_y = max(8, int(round(10 * scale)))
    bw = pad_x * 2 + tw
    bh = pad_y * 2 + th

    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [0, 0, bw - 1, bh - 1],
        radius=max(6, int(round(10 * scale))),
        fill=(12, 16, 24, 198),
        outline=(229, 154, 60, 215),
        width=2,
    )
    draw.text((pad_x, pad_y - bbox[1]), disp, font=font, fill=(244, 238, 224, 245))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def maybe_overlay_related_cta(
    ffmpeg: str,
    in_mp4: Path,
    out_mp4: Path,
    episode: Dict[str, Any],
    width: int,
    height: int,
    fps: int,
    tmp_dir: Path,
) -> Path:
    """Burn a silent 2.2s visual pointer at the end of a Short directing viewers to the Related Video link."""
    cta_label = str(episode.get("related_video_cta_label") or "").strip()
    if not cta_label:
        return in_mp4
    badge_png = tmp_dir / f"{out_mp4.stem}_related_cta.png"
    rendered = render_related_cta_badge_png(cta_label, badge_png, width, height)
    if not rendered:
        return in_mp4

    clip_dur = probe_duration(in_mp4, fallback=3.0)
    show_dur = min(2.4, max(0.8, clip_dur - 0.25))
    start_sec = max(0.10, clip_dur - show_dur - 0.10)
    end_sec = max(start_sec + 0.5, clip_dur - 0.05)
    fade_d = min(0.25, (end_sec - start_sec) * 0.25)

    is_portrait = int(height) > int(width)
    if is_portrait:
        ox = "(W-w)/2"
        oy = str(int(round(int(height) * 0.715)))
    else:
        ox = "56"
        oy = "H-h-96"

    fc = (
        f"[1:v]format=rgba,"
        f"fade=t=in:st={start_sec:.3f}:d={fade_d:.3f}:alpha=1,"
        f"fade=t=out:st={max(start_sec, end_sec - fade_d):.3f}:d={fade_d:.3f}:alpha=1[ctabadge];"
        f"[0:v][ctabadge]overlay=x={ox}:y={oy}:shortest=1:enable='between(t,{start_sec:.3f},{end_sec:.3f})'[vout]"
    )
    cmd = [
        ffmpeg, "-y",
        "-i", str(in_mp4),
        "-loop", "1", "-t", f"{clip_dur:.3f}", "-i", str(rendered),
        "-filter_complex", fc,
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-r", str(fps), "-pix_fmt", "yuv420p", "-an",
        str(out_mp4),
    ]
    try:
        run_ffmpeg(cmd)
        return out_mp4
    except Exception as exc:
        print(f"  [warn] related CTA badge overlay failed ({exc}); keeping clean clip.")
        return in_mp4


def collect_visual_sfx_events(
    item: dict,
    vis_start_t: float,
    clips_dir: Path,
    episode_id: str,
    manifest_shots: dict,
) -> List[Dict[str, Any]]:
    """Gather all SFX sources for a visual: MMAudio generated wav, sfx_ref, and/or timed sfx_events."""
    events: List[Dict[str, Any]] = []
    sid = item["id"]
    mode = item.get("mode", "t2v")
    default_vol = float(item.get("sfx_volume", 0.48))

    sfx_ref = (item.get("sfx_ref") or "").strip()
    if sfx_ref:
        p = resolve_optional_path(sfx_ref, [clips_dir])
        if p:
            events.append({"path": p, "start_sec": vis_start_t, "volume": default_vol, "frame_synced": False})
    else:
        # Look for MMAudio generated SFX file
        m_sfx = (manifest_shots.get(sid) or {}).get("sfx_file", "")
        for cand in (
            m_sfx,
            str(clips_dir / "sfx" / f"{sid}.wav"),
            str(clips_dir / "sfx" / f"{sid}.flac"),
            str(ROOT / "outputs" / episode_id / "sfx" / f"{sid}.wav"),
            str(ROOT / "outputs" / episode_id / "sfx" / f"{sid}.flac"),
        ):
            p = resolve_optional_path(cand, [clips_dir])
            if p:
                events.append({
                    "path": p,
                    "start_sec": vis_start_t,
                    "volume": default_vol,
                    "frame_synced": mode in ("t2v", "i2v", "i2v_14b", "s2v", "ltx25_av", "stock"),
                })
                break

    for ev in item.get("sfx_events", []) or []:
        ev_path = resolve_optional_path(ev.get("path", ""), [clips_dir])
        if ev_path:
            events.append({
                "path": ev_path,
                "start_sec": max(0.0, vis_start_t + float(ev.get("offset_sec", 0.0))),
                "volume": float(ev.get("volume", 0.55)),
                "frame_synced": False,
            })

    return events


def sync_video_with_audio(
    ffmpeg: str,
    video_mp4: Path,
    audio_path: Optional[Path],
    out_mp4: Path,
    fps: int,
    pad_sec: float = 0.35,
    sfx_events: Optional[List[Dict[str, Any]]] = None,
    sfx_ducking: bool = True,
    sfx_lowpass_hz: Optional[int] = None,
    voice_polish: Any = "none",
) -> float:
    """
    Mux continuous narration audio + timed per-visual SFX/foley onto a video clip/segment.
    - If video is shorter than narration + pad_sec: gently slows video (up to 1.30x)
      and/or clones final frame (tpad) so narrator is NEVER clipped.
    - Frame-synced MMAudio SFX automatically adjusts via atempo=(1/stretch) and scaled
      adelay so footsteps & meteor impacts stay locked to video frames even under slow-mo!
    - Gentle sidechaincompress (ratio=2.2) keeps SFX punchy while narrator remains crisp.
    Returns exact output duration in seconds.
    """
    vid_dur = probe_duration(video_mp4, fallback=4.0)
    has_vo = audio_path is not None and audio_path.exists()
    sfx_list = sfx_events or []

    if not has_vo and not sfx_list:
        run_ffmpeg([
            ffmpeg, "-y", "-i", str(video_mp4),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-shortest",
            "-c:v", "copy",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            str(out_mp4),
        ])
        return probe_duration(out_mp4, fallback=vid_dur)

    aud_dur = probe_duration(audio_path, fallback=vid_dur) if has_vo and audio_path is not None else 0.0
    target_dur = max(vid_dur, aud_dur + pad_sec) if has_vo else vid_dur

    stretch = 1.0
    v_filters: List[str] = []
    if vid_dur + 0.08 < target_dur:
        stretch = min(1.30, target_dur / max(0.5, vid_dur))
        if stretch > 1.01:
            v_filters.append(f"setpts={stretch:.4f}*PTS")
        stretched_dur = vid_dur * stretch
        rem = target_dur - stretched_dur
        if rem > 0.05:
            v_filters.append(f"tpad=stop_mode=clone:stop_duration={rem:.3f}")
        v_filters.append(f"fps={fps}")
        v_filters.append("format=yuv420p")

    cmd = [ffmpeg, "-y", "-i", str(video_mp4)]
    if has_vo and audio_path is not None:
        cmd.extend(["-i", str(audio_path)])
    else:
        cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])

    vo_polish_chain = build_voice_polish_filter(voice_polish) if has_vo else ""
    vo_prefix = f"aformat=sample_rates=48000:channel_layouts=stereo,{vo_polish_chain}," if vo_polish_chain else "aformat=sample_rates=48000:channel_layouts=stereo,"

    filter_parts: List[str] = []
    if not sfx_list:
        filter_parts.append(f"[1:a]{vo_prefix}apad[aout]")
    else:
        sfx_labels: List[str] = []
        for idx, ev in enumerate(sfx_list):
            in_idx = 2 + idx
            cmd.extend(["-i", str(ev["path"])])
            adj_ms = max(0, int(round(float(ev["start_sec"]) * stretch * 1000)))
            chain = [f"[{in_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo"]
            if ev.get("frame_synced") and stretch > 1.01:
                chain.append(f"atempo={1.0 / stretch:.4f}")
            if sfx_lowpass_hz and sfx_lowpass_hz > 200:
                chain.append(f"lowpass=f={int(sfx_lowpass_hz)}")
            chain.append(f"volume={float(ev['volume']):.3f}")
            if adj_ms > 0:
                chain.append(f"adelay={adj_ms}|{adj_ms}")
            lbl = f"[sfx_{idx}]"
            filter_parts.append(",".join(chain) + lbl)
            sfx_labels.append(lbl)

        if len(sfx_labels) == 1:
            filter_parts.append(f"{sfx_labels[0]}apad[sfx_bus]")
        else:
            filter_parts.append(
                f"{''.join(sfx_labels)}amix=inputs={len(sfx_labels)}:duration=longest:normalize=0,apad[sfx_bus]"
            )

        if has_vo:
            if sfx_ducking:
                filter_parts.append(f"[1:a]{vo_prefix}apad,asplit=2[vo_main][vo_sfx_sc]")
                filter_parts.append(
                    "[sfx_bus][vo_sfx_sc]sidechaincompress=threshold=0.03:ratio=2.2:attack=80:release=350:makeup=1[sfx_out]"
                )
            else:
                filter_parts.append(f"[1:a]{vo_prefix}apad[vo_main]")
                filter_parts.append("[sfx_bus]acopy[sfx_out]")
            filter_parts.append("[vo_main][sfx_out]amix=inputs=2:duration=first:dropout_transition=1:normalize=0[aout]")
        else:
            filter_parts.append("[sfx_bus]acopy[aout]")

    cmd.extend(["-filter_complex", ";".join(filter_parts)])
    if v_filters:
        cmd.extend([
            "-vf", ",".join(v_filters),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        ])
    else:
        cmd.extend(["-c:v", "copy"])

    cmd.extend([
        "-map", "0:v:0", "-map", "[aout]",
        "-t", f"{target_dur:.3f}",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
        str(out_mp4),
    ])
    run_ffmpeg(cmd)
    return probe_duration(out_mp4, fallback=target_dur)


def format_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


_DANGLING_TAIL_WORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "with", "from", "by",
    "and", "or", "but", "as",
}


_RE_SUB_PAUSE_TAG = re.compile(r"\[\s*\d+(?:\.\d+)?s\s+pause[^\]]*\]", re.IGNORECASE)


def sanitize_subtitle_text(text: str) -> str:
    """
    Remove inline pause markers, replace AI-style em/en-dashes and ellipses with clean
    natural punctuation, and preserve grammatical compound hyphens with non-breaking
    hyphens so libass never breaks a hyphenated word across lines.
    """
    out = _RE_SUB_PAUSE_TAG.sub(" ", text or "")
    out = re.sub(r"\s+", " ", out).strip()
    if not out:
        return ""
    # Strip leading/trailing em-dash continuation markers cleanly
    out = re.sub(r"^[—–]\s*", "", out)
    out = re.sub(r"\s*[—–]$", ",", out)
    # Replace ellipsis (...) with crisp comma
    out = re.sub(r"\s*\.{3,}\s*", ", ", out)
    # Replace em-dash / en-dash between words/clauses (not numeric ranges like 1914-1918)
    out = re.sub(r"(?<!\d)\s*[—–]\s*(?!\d)", ", ", out)
    # Replace spaced hyphen between clauses (' - ') with comma
    out = re.sub(r"\s+-\s+", ", ", out)
    # Clean any accidental duplicate punctuation/spaces
    out = re.sub(r",\s*,+", ", ", out)
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def prevent_orphan_hyphens(text: str) -> str:
    """Replace intra-word ASCII hyphen with non-breaking hyphen (U+2011) so captions never wrap on '-'."""
    return re.sub(r"(?<=\w)-(?=\w)", "\u2011", text)


def _split_long_clause(words: List[str], max_words: int) -> List[str]:
    """Split a long clause without leaving dangling articles/prepositions at cue end."""
    out: List[str] = []
    i = 0
    n = len(words)
    while i < n:
        end = min(n, i + max_words)
        if end < n:
            while (end - i) > 2 and words[end - 1].lower().strip(",.;:!?\"'()") in _DANGLING_TAIL_WORDS:
                end -= 1
        out.append(" ".join(words[i:end]))
        i = end
    return out


def chunk_subtitle_text(text: str, max_words: int = 9) -> List[str]:
    """Break long documentary narration into crisp human-edited cues (<= max_words per cue)."""
    text = sanitize_subtitle_text(text)
    if not text:
        return []
    # First split on sentence/clause boundaries while keeping punctuation
    clauses = [c.strip() for c in re.split(r"(?<=[.!?;,])\s+", text) if c.strip()]
    chunks: List[str] = []
    buf: List[str] = []

    for clause in clauses:
        words = clause.split()
        if len(words) > max_words:
            if buf:
                chunks.append(" ".join(buf))
                buf = []
            chunks.extend(_split_long_clause(words, max_words))
        elif len(buf) + len(words) <= max_words:
            buf.extend(words)
        else:
            if buf:
                chunks.append(" ".join(buf))
            buf = list(words)
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def write_chunked_srt(
    entries: List[Tuple[str, float]],
    srt_path: Path,
    max_words: int = 9,
    unit_starts: Optional[List[float]] = None,
    unit_speech_durs: Optional[List[Optional[float]]] = None,
    unit_audio_paths: Optional[List[Optional[Path]]] = None,
    subtitle_align: str = "proportional",
    language: str = "en",
) -> int:
    """
    Write phrase-chunked .srt using actual ffprobe durations & exact unit start times for zero drift.
    When subtitle_align is 'whisper' (or 'auto' if faster-whisper is installed) and unit_audio_paths
    are provided, aligns display chunks to actual spoken word timestamps (~20ms) while preserving
    editorial display text and falling back cleanly to proportional chunking if unavailable.
    """
    use_whisper = str(subtitle_align or "proportional").strip().lower() in ("whisper", "auto")
    align_fn = None
    if use_whisper and unit_audio_paths:
        try:
            import subtitle_aligner as _sa
            if _sa.is_whisper_available():
                align_fn = _sa.align_chunks_to_wav
        except Exception:
            align_fn = None

    lines: List[str] = []
    t = 0.0
    idx = 1
    for i, (text, dur) in enumerate(entries):
        seg_start = float(unit_starts[i]) if (unit_starts is not None and i < len(unit_starts)) else t
        next_start = (
            float(unit_starts[i + 1])
            if (unit_starts is not None and (i + 1) < len(unit_starts))
            else None
        )
        sp_dur = (
            unit_speech_durs[i]
            if (unit_speech_durs is not None and i < len(unit_speech_durs))
            else None
        )
        eff_dur = min(dur, float(sp_dur) + 0.20) if (sp_dur is not None and float(sp_dur) > 0.2) else dur
        seg_end_cap = seg_start + eff_dur - 0.05
        if next_start is not None:
            seg_end_cap = min(seg_end_cap, next_start - 0.05)
        span_dur = max(0.35, seg_end_cap - seg_start)
        chunks = chunk_subtitle_text(text, max_words=max_words)
        if chunks:
            aligned_cues = None
            wav_p = unit_audio_paths[i] if (unit_audio_paths is not None and i < len(unit_audio_paths)) else None
            if align_fn is not None and wav_p is not None and wav_p.exists():
                aligned_cues = align_fn(
                    wav_p, chunks, seg_start=seg_start, seg_end_cap=seg_end_cap, language=language,
                )
            if aligned_cues:
                for c_st, c_en, c_txt in aligned_cues:
                    safe_cue = prevent_orphan_hyphens(c_txt)
                    lines.append(f"{idx}\n{format_srt_time(c_st)} --> {format_srt_time(c_en)}\n{safe_cue}\n")
                    idx += 1
            else:
                margin = min(0.12, span_dur * 0.08)
                usable = max(0.3, span_dur - margin)
                total_chars = sum(max(1, len(c)) for c in chunks)
                cur = seg_start + margin
                for c in chunks:
                    span = usable * (max(1, len(c)) / total_chars)
                    end = min(seg_end_cap, cur + span)
                    if end <= cur + 0.05:
                        end = min(seg_end_cap, cur + 0.25) if seg_end_cap > cur + 0.05 else (cur + 0.20)
                    safe_cue = prevent_orphan_hyphens(c)
                    lines.append(f"{idx}\n{format_srt_time(cur)} --> {format_srt_time(end)}\n{safe_cue}\n")
                    idx += 1
                    cur = end
        t = seg_start + dur
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return idx - 1


def compute_mute_and_silence_windows(
    unit_starts: List[float],
    unit_durations: List[float],
    seg_audio_flags: List[Dict[str, Any]],
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """
    Compute non-overlapping ambient_mute, bgm_mute, and total_silence windows.
    Clamps every window strictly before the next segment starts (critical when
    segment_crossfade_sec > 0 so tail_silence_sec never mutes the start of the
    following segment) and after speech_dur + 0.15s so final words are never clipped.
    """
    ambient_mute_windows: List[Tuple[float, float]] = []
    bgm_mute_windows: List[Tuple[float, float]] = []
    total_silence_windows: List[Tuple[float, float]] = []
    n = len(unit_starts)
    for i, (u_start, u_dur, flags) in enumerate(zip(unit_starts, unit_durations, seg_audio_flags)):
        has_next = (i + 1) < n
        next_start = float(unit_starts[i + 1]) if has_next else (u_start + u_dur)
        seg_bound = min(u_start + u_dur, next_start)
        if flags.get("ambient_mute") and seg_bound > u_start + 0.05:
            ambient_mute_windows.append((u_start, seg_bound))
        if flags.get("bgm_mute") and seg_bound > u_start + 0.05:
            bgm_mute_windows.append((u_start, seg_bound))
        t_sil = float(flags.get("tail_silence_sec", 0.0))
        if t_sil > 0.05:
            sp_dur = float(flags.get("speech_dur", 0.0))
            speech_guard = (u_start + sp_dur + 0.15) if sp_dur > 0.05 else u_start
            sil_start = max(u_start, speech_guard, u_start + u_dur - t_sil)
            sil_end = min(u_start + u_dur, next_start - 0.05) if has_next else (u_start + u_dur)
            if sil_end > sil_start + 0.05:
                total_silence_windows.append((sil_start, sil_end))
    return ambient_mute_windows, bgm_mute_windows, total_silence_windows


def escape_subtitles_path(path: Path) -> str:
    """Escape file path for FFmpeg libass subtitles= filter on Windows & Linux."""
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _build_between_expr(windows: List[Tuple[float, float]]) -> str:
    return "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in windows if e > s)


COLOR_GRADE_PRESETS: Dict[str, str] = {
    "none": "",
    "calm_space": "eq=contrast=1.06:brightness=-0.02:saturation=0.92,colorbalance=bs=0.06:bm=0.03:rs=-0.03,vignette=PI/5.5,noise=alls=3:allf=t+u",
    "venus_amber": "eq=contrast=1.07:brightness=-0.01:saturation=1.04,colorbalance=rh=0.05:gh=0.02:bs=-0.04,vignette=PI/5.5,noise=alls=4:allf=t+u",
    "abyss_teal": "eq=contrast=1.08:brightness=-0.03:saturation=0.94,colorbalance=bs=0.07:gs=0.04:rs=-0.05,vignette=PI/5.0,noise=alls=4:allf=t+u",
    "archival_film": "eq=contrast=1.05:brightness=0.0:saturation=0.86,colorbalance=rh=0.04:gh=0.02:bh=-0.03,vignette=PI/4.8,noise=alls=6:allf=t+u",
    "warm_desert": "eq=contrast=1.05:brightness=0.0:saturation=1.03,colorbalance=rh=0.04:gh=0.02:bm=-0.02,vignette=PI/5.5,noise=alls=3:allf=t+u",
}


def build_chapter_bgm_bed(
    ffmpeg: str,
    unit_starts: List[float],
    unit_durations: List[float],
    unit_bgm_paths: List[Optional[Path]],
    out_wav: Path,
    crossfade_sec: float = 2.5,
) -> Optional[Path]:
    """
    Build a continuous multi-chapter BGM WAV bed with smooth triangular crossfades
    when segments specify different bgm_path moods. Returns the single BGM path
    directly (zero overhead) if all segments share one track.
    """
    if not unit_starts or not unit_bgm_paths:
        return None
    non_none = [p for p in unit_bgm_paths if p is not None and p.exists()]
    if not non_none:
        return None
    distinct = {str(p.resolve()) for p in non_none}
    if len(distinct) == 1 and all(p is not None for p in unit_bgm_paths):
        return non_none[0]

    spans: List[Tuple[Optional[Path], float]] = []
    n = len(unit_starts)
    for i in range(n):
        u_start = float(unit_starts[i])
        u_end = float(unit_starts[i + 1]) if (i + 1) < n else (u_start + float(unit_durations[i]))
        span_dur = max(0.25, u_end - u_start)
        bp = unit_bgm_paths[i] if (i < len(unit_bgm_paths) and unit_bgm_paths[i] is not None and unit_bgm_paths[i].exists()) else None
        key = str(bp.resolve()) if bp is not None else None
        if spans:
            prev_bp, prev_dur = spans[-1]
            prev_key = str(prev_bp.resolve()) if prev_bp is not None else None
            if prev_key == key:
                spans[-1] = (prev_bp, prev_dur + span_dur)
                continue
        spans.append((bp, span_dur))

    if len(spans) == 1:
        return spans[0][0]

    min_span = min(d for _p, d in spans)
    eff_xf = round(min(float(crossfade_sec), max(0.15, min_span * 0.35)), 3)

    cmd = [ffmpeg, "-y"]
    filter_parts: List[str] = []
    for idx, (bp, dur) in enumerate(spans):
        extra_left = (eff_xf * 0.5) if idx > 0 else 0.0
        extra_right = (eff_xf * 0.5) if idx < len(spans) - 1 else 0.0
        trim_dur = max(0.25, dur + extra_left + extra_right)
        if bp is not None:
            cmd.extend(["-stream_loop", "-1", "-i", str(bp)])
        else:
            cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
        filter_parts.append(
            f"[{idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{trim_dur:.3f},asetpts=PTS-STARTPTS[b{idx}]"
        )

    cur_lbl = "[b0]"
    for idx in range(1, len(spans)):
        out_lbl = "[bgm_out]" if idx == len(spans) - 1 else f"[bxf{idx}]"
        filter_parts.append(f"{cur_lbl}[b{idx}]acrossfade=d={eff_xf:.3f}:c1=tri:c2=tri{out_lbl}")
        cur_lbl = out_lbl

    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", cur_lbl,
        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
        str(out_wav),
    ])
    run_ffmpeg(cmd)
    return out_wav


def apply_mastering_and_beds(
    ffmpeg: str,
    merged_mp4: Path,
    out_path: Path,
    ambient_path: Optional[Path],
    ambient_vol: float,
    bgm_path: Optional[Path],
    bgm_vol: float,
    ducking: bool,
    loudnorm: bool,
    burn_srt_path: Optional[Path] = None,
    is_portrait: bool = False,
    subtitle_margin_v: Optional[int] = None,
    ambient_mute_windows: Optional[List[Tuple[float, float]]] = None,
    bgm_mute_windows: Optional[List[Tuple[float, float]]] = None,
    total_silence_windows: Optional[List[Tuple[float, float]]] = None,
    end_black_sec: float = 0.0,
    end_audio_fade_sec: float = 1.1,
    color_grade: str = "none",
    film_grain: int = 0,
) -> str:
    """
    Mix ambient bed & BGM (with optional sidechaincompress ducking under narrator),
    apply YouTube -14 LUFS loudness normalization, optional film grain, and optionally burn in captions.
    """
    has_ambient = ambient_path is not None and ambient_path.exists()
    has_bgm = bgm_path is not None and bgm_path.exists()
    has_burn = burn_srt_path is not None and burn_srt_path.exists() and burn_srt_path.stat().st_size > 0
    grade_key = str(color_grade or "none").strip().lower()
    grade_filter = COLOR_GRADE_PRESETS.get(grade_key, "")
    grain_strength = max(0, min(12, int(film_grain or 0)))

    if not has_ambient and not has_bgm and not loudnorm and not has_burn and not grade_filter and grain_strength <= 0:
        shutil.copy2(merged_mp4, out_path)
        return "none"

    cmd = [ffmpeg, "-y", "-i", str(merged_mp4)]
    input_idx = 1
    filter_parts: List[str] = []
    tags: List[str] = []

    if has_bgm and ducking:
        filter_parts.append("[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[vo_main][vo_sc]")
        vo_label = "[vo_main]"
    else:
        filter_parts.append("[0:a]aformat=sample_rates=48000:channel_layouts=stereo[vo_main]")
        vo_label = "[vo_main]"

    mix_inputs = [vo_label]

    if has_ambient:
        cmd.extend(["-stream_loop", "-1", "-i", str(ambient_path)])
        amb_mute_filter = ""
        if ambient_mute_windows:
            a_expr = _build_between_expr(ambient_mute_windows)
            if a_expr:
                amb_mute_filter = f",volume=0:enable='{a_expr}'"
                tags.append(f"amb_cut={len(ambient_mute_windows)}")
        filter_parts.append(
            f"[{input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={ambient_vol:.3f}{amb_mute_filter}[amb]"
        )
        mix_inputs.append("[amb]")
        tags.append(f"ambient={ambient_vol:.2f}")
        input_idx += 1

    if has_bgm:
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        bgm_mute_filter = ""
        if bgm_mute_windows:
            expr = _build_between_expr(bgm_mute_windows)
            if expr:
                bgm_mute_filter = f",volume=0:enable='{expr}'"
                tags.append(f"bgm_cut={len(bgm_mute_windows)}")
        filter_parts.append(
            f"[{input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.3f}{bgm_mute_filter}[bgm_lvl]"
        )
        if ducking:
            filter_parts.append(
                "[bgm_lvl][vo_sc]sidechaincompress=threshold=0.018:ratio=6:attack=80:release=450:makeup=1[bgm_out]"
            )
            mix_inputs.append("[bgm_out]")
            tags.append(f"bgm={bgm_vol:.2f}(ducked)")
        else:
            mix_inputs.append("[bgm_lvl]")
            tags.append(f"bgm={bgm_vol:.2f}")
        input_idx += 1

    if len(mix_inputs) > 1:
        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=2:normalize=0[mixed]"
        )
        cur_audio = "[mixed]"
    else:
        cur_audio = vo_label

    if total_silence_windows:
        sil_expr = _build_between_expr(total_silence_windows)
        if sil_expr:
            filter_parts.append(f"{cur_audio}volume=0:enable='{sil_expr}'[sil_cut]")
            cur_audio = "[sil_cut]"
            tags.append(f"dead_silence={len(total_silence_windows)}")

    merged_dur = probe_duration(merged_mp4, fallback=10.0)
    fade_chain = ""
    if merged_dur > 2.5:
        out_fade_d = max(0.4, float(end_audio_fade_sec))
        fade_out_start = max(0.5, merged_dur - out_fade_d)
        fade_chain = f",afade=t=in:st=0:d=0.45,afade=t=out:st={fade_out_start:.3f}:d={out_fade_d:.2f}"
        tags.append("afade")

    if loudnorm:
        filter_parts.append(f"{cur_audio}loudnorm=I=-14:TP=-1.5:LRA=11{fade_chain}[aout]")
        tags.append("loudnorm=-14LUFS")
    else:
        filter_parts.append(f"{cur_audio}alimiter=limit=0.95{fade_chain}[aout]")

    v_map = "0:v:0"
    v_codec_args = ["-c:v", "copy"]
    v_chain_parts: List[str] = []
    if grade_filter:
        v_chain_parts.append(grade_filter)
        tags.append(f"grade={grade_key}")
    if grain_strength > 0 and "noise=" not in grade_filter:
        v_chain_parts.append(f"noise=alls={grain_strength}:allf=t+u")
        tags.append(f"grain={grain_strength}")
    if has_burn and burn_srt_path is not None:
        esc_srt = escape_subtitles_path(burn_srt_path)
        if is_portrait:
            mv = int(subtitle_margin_v) if subtitle_margin_v is not None else 86
            style = (
                f"FontName=Arial,FontSize=13,Bold=1,PrimaryColour=&H00FFFFFF,"
                f"OutlineColour=&H00000000,BorderStyle=1,Outline=1.8,Shadow=1,Alignment=2,MarginV={mv},MarginL=16,MarginR=16"
            )
        else:
            mv = int(subtitle_margin_v) if subtitle_margin_v is not None else 24
            style = (
                f"FontName=Arial,FontSize=19,Bold=1,PrimaryColour=&H00FFFFFF,"
                f"OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV={mv}"
            )
        v_chain_parts.append(f"subtitles=filename='{esc_srt}':force_style='{style}'")
        tags.append("burn_subs")
    if end_black_sec > 0.05 and merged_dur > end_black_sec + 0.5:
        fade_v_st = max(0.0, merged_dur - end_black_sec)
        v_chain_parts.append(f"fade=t=out:st={fade_v_st:.3f}:d={end_black_sec:.3f}")
        tags.append(f"fade_black={end_black_sec:.1f}s")
    if v_chain_parts:
        filter_parts.append(f"[0:v]{','.join(v_chain_parts)}[vout]")
        v_map = "[vout]"
        v_codec_args = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]

    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", v_map, "-map", "[aout]",
        *v_codec_args,
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
        "-shortest",
        str(out_path),
    ])
    run_ffmpeg(cmd)
    return ", ".join(tags) if tags else "none"


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble clips into final YouTube MP4 with FFmpeg (v2.5)")
    parser.add_argument("--episode", required=True, help="Path to episode JSON")
    parser.add_argument("--clips-dir", default="", help="Directory containing rendered outputs / keyframes / audio (defaults to outputs/<episode_id>)")
    parser.add_argument("--out", default="", help="Final output .mp4 path (defaults to outputs/<episode_id>/final/<episode_id>_final.mp4)")
    parser.add_argument("--ambient", default="", help="Optional continuous ambient bed audio file override")
    parser.add_argument("--ambient-vol", type=float, default=None, help="Ambient bed volume multiplier")
    parser.add_argument("--bgm", default="", help="Optional BGM audio file override")
    parser.add_argument("--bgm-vol", type=float, default=None, help="BGM volume multiplier")
    parser.add_argument("--crossfade", type=float, default=None, help="Optional visual crossfade seconds between segment visuals")
    parser.add_argument("--segment-crossfade", type=float, default=None, help="Optional A/V crossfade seconds between documentary segments (e.g. 0.8 for Calm Space style)")
    parser.add_argument("--no-ducking", action="store_true", help="Disable sidechaincompress BGM ducking")
    parser.add_argument("--no-loudnorm", action="store_true", help="Disable YouTube -14 LUFS loudness normalization")
    parser.add_argument("--burn-subtitles", action="store_true", help="Burn .srt subtitles into video (ideal for YouTube Shorts)")
    parser.add_argument("--color-grade", default="", help="Optional unified film color grade preset (calm_space, venus_amber, abyss_teal, archival_film, warm_desert)")
    parser.add_argument("--output-resolution", default="", help="Optional mastering output resolution override (e.g. 1080p, 1440p, 1920x1080, 2560x1440) for VP9/TV sharpness")
    parser.add_argument("--film-grain", type=int, default=None, help="Optional subtle film grain strength (0-12, recommended 3 for dark space skies)")
    parser.add_argument("--voice-polish", default="", help="Optional narrator broadcast EQ/compressor preset (documentary | none)")
    parser.add_argument("--subtitle-align", default="", choices=["", "proportional", "whisper", "auto"], help="Subtitle timestamp alignment mode")
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ERROR: ffmpeg not found on PATH.", file=sys.stderr)
        return 1

    episode = json.loads(Path(args.episode).read_text(encoding="utf-8"))
    ep_id = episode["episode_id"]
    clips_dir = Path(args.clips_dir) if args.clips_dir else (Path(__file__).resolve().parent.parent / "outputs" / ep_id)
    out_path = Path(args.out) if args.out else (clips_dir / "final" / f"{ep_id}_final.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_w, base_h = episode.get("resolution", [1280, 720])
    out_res_spec = args.output_resolution or episode.get("output_resolution") or ""
    width, height = parse_output_resolution(out_res_spec, int(base_w), int(base_h))
    is_portrait = int(height) > int(width)
    res_scale = (int(height) / 1280.0) if is_portrait else (int(height) / 720.0)
    fps = int(episode.get("fps", 24))
    pad_sec = float(episode.get("audio_pad_sec", 0.35))
    crossfade_sec = args.crossfade if args.crossfade is not None else float(episode.get("crossfade_sec", 0.0))
    seg_crossfade_sec = (
        args.segment_crossfade if args.segment_crossfade is not None else float(episode.get("segment_crossfade_sec", 0.0))
    )
    burn_subtitles = bool(args.burn_subtitles or episode.get("burn_subtitles", False))
    sub_max_words = int(episode.get("subtitle_max_words", 5 if is_portrait else 9))
    sub_margin_v = int(episode["subtitle_margin_v"]) if episode.get("subtitle_margin_v") is not None else None
    banner_persistent = bool(episode.get("chapter_banner_persistent", False))
    banner_style = str(episode.get("chapter_banner_style", "default") or "default")
    ep_sfx_lowpass = int(episode["sfx_lowpass_hz"]) if episode.get("sfx_lowpass_hz") else None
    end_black_sec = float(episode.get("end_black_sec", 0.0))
    end_audio_fade_sec = float(episode.get("end_audio_fade_sec", 1.1))
    if is_portrait and bool(episode.get("loop_ending", False)):
        # Seamless Shorts auto-replay loop (>100% APV): strip trailing black screen & long fade-out
        end_black_sec = 0.0
        end_audio_fade_sec = min(end_audio_fade_sec, 0.12)
    color_grade = (args.color_grade or episode.get("color_grade") or "none").strip().lower()
    raw_grain = args.film_grain if args.film_grain is not None else episode.get("film_grain", 0)
    film_grain = 3 if raw_grain is True else int(raw_grain or 0)
    voice_polish = args.voice_polish if args.voice_polish else episode.get("voice_polish", "none")
    subtitle_align = (args.subtitle_align or episode.get("subtitle_align") or "proportional").strip().lower()
    ep_language = str(episode.get("language", "en") or "en")

    ambient_path = resolve_optional_path(args.ambient or episode.get("ambient_bed_path") or "", [clips_dir])
    ambient_vol = args.ambient_vol if args.ambient_vol is not None else float(episode.get("ambient_volume", 0.12))
    bgm_path = resolve_optional_path(args.bgm or episode.get("bgm_path") or "", [clips_dir])
    bgm_vol = args.bgm_vol if args.bgm_vol is not None else float(episode.get("bgm_volume", 0.16))

    ducking = (not args.no_ducking) and bool(episode.get("ducking", True))
    loudnorm = (not args.no_loudnorm) and bool(episode.get("loudnorm", True))

    # Load optional audio_manifest.json & manifest.json
    audio_manifest: Dict[str, Any] = {}
    am_path = clips_dir / "audio_manifest.json"
    if not am_path.exists():
        am_path = ROOT / "outputs" / episode["episode_id"] / "audio_manifest.json"
    if am_path.exists():
        try:
            audio_manifest = json.loads(am_path.read_text(encoding="utf-8"))
        except Exception:
            audio_manifest = {}

    run_manifest: Dict[str, Any] = {}
    rm_path = clips_dir / "manifest.json"
    if rm_path.exists():
        try:
            run_manifest = json.loads(rm_path.read_text(encoding="utf-8"))
        except Exception:
            run_manifest = {}

    am_shots = audio_manifest.get("shots", {})
    am_segs = audio_manifest.get("segments", {})
    rm_shots = run_manifest.get("shots", {})

    srt_entries: List[Tuple[str, float]] = []
    unit_durations: List[float] = []
    seg_audio_flags: List[Dict[str, Any]] = []
    unit_audio_paths: List[Optional[Path]] = []
    unit_bgm_paths: List[Optional[Path]] = []
    unit_count = 0
    total_sfx_events = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        assembled_units: List[Path] = []

        # ---- FORMAT A: DOCUMENTARY SEGMENTS (continuous narration + timed SFX across multi-clip B-roll) ----
        if episode.get("segments"):
            total_segs = len(episode["segments"])
            for s_idx, seg in enumerate(episode["segments"]):
                seg_id = seg["id"]
                print(f"[assemble] Segment {s_idx + 1}/{total_segs}: {seg_id} ({len(seg.get('visuals', []))} visuals @ {width}x{height})...", flush=True)
                seg_am = am_segs.get(seg_id, {})
                seg_text = (seg.get("narration") or seg.get("dialogue") or "").strip()

                seg_audio: Optional[Path] = None
                for cand_a in (
                    seg.get("audio_ref", ""),
                    seg_am.get("audio_path", ""),
                    str(clips_dir / "audio" / f"{seg_id}.wav"),
                    str(ROOT / "outputs" / episode["episode_id"] / "audio" / f"{seg_id}.wav"),
                ):
                    p = resolve_optional_path(cand_a, [clips_dir])
                    if p:
                        seg_audio = p
                        break

                vis_clips: List[Path] = []
                seg_visuals = seg.get("visuals", [])
                for v_idx, vis in enumerate(seg_visuals):
                    vid = vis["id"]
                    v_am = am_shots.get(vid, {})
                    t_dur = float(v_am.get("target_duration_sec", vis.get("duration_sec", 4.0)))
                    v_out = tmp_dir / f"seg{s_idx:02d}_v{v_idx:02d}_{vid}.mp4"
                    prepare_video_only_visual(
                        ffmpeg, vis, clips_dir, v_out, t_dur, width, height, fps, rm_shots
                    )
                    if vis.get("callout"):
                        v_out = maybe_overlay_callout_card(
                            ffmpeg, v_out, tmp_dir / f"seg{s_idx:02d}_v{v_idx:02d}_{vid}_card.mp4",
                            vis.get("callout"), width, height, fps, tmp_dir,
                        )
                    vis_clips.append(v_out)
                    unit_count += 1

                seg_vid_raw = tmp_dir / f"seg{s_idx:02d}_vid_raw.mp4"
                vis_starts = concat_video_clips(ffmpeg, vis_clips, seg_vid_raw, tmp_dir, fps, crossfade_sec=crossfade_sec)

                seg_sfx_events: List[Dict[str, Any]] = []
                for vis, v_start in zip(seg_visuals, vis_starts):
                    seg_sfx_events.extend(
                        collect_visual_sfx_events(vis, v_start, clips_dir, episode["episode_id"], rm_shots)
                    )
                total_sfx_events += len(seg_sfx_events)

                seg_vid_titled = maybe_overlay_chapter_title(
                    ffmpeg, seg_vid_raw, tmp_dir / f"seg{s_idx:02d}_titled.mp4",
                    seg.get("chapter_title", ""), fps, is_portrait=is_portrait,
                    persistent=banner_persistent, banner_style=banner_style,
                    res_scale=res_scale,
                )
                if s_idx == 0:
                    seg_vid_titled = maybe_overlay_ai_disclosure(
                        ffmpeg, seg_vid_titled, tmp_dir / f"seg{s_idx:02d}_disclosed.mp4",
                        episode, width, height, fps, tmp_dir,
                    )
                if s_idx == total_segs - 1 and episode.get("related_video_cta_label"):
                    seg_vid_titled = maybe_overlay_related_cta(
                        ffmpeg, seg_vid_titled, tmp_dir / f"seg{s_idx:02d}_cta.mp4",
                        episode, width, height, fps, tmp_dir,
                    )

                seg_speech_dur = probe_duration(seg_audio, fallback=0.0) if (seg_audio and seg_audio.exists()) else 0.0
                seg_tail_sil = float(seg.get("tail_silence_sec", 0.0))
                seg_pad = float(seg.get("pad_sec", pad_sec)) + seg_tail_sil
                seg_lp = int(seg["sfx_lowpass_hz"]) if seg.get("sfx_lowpass_hz") else ep_sfx_lowpass
                seg_final = tmp_dir / f"seg{s_idx:02d}_muxed.mp4"
                seg_dur = sync_video_with_audio(
                    ffmpeg, seg_vid_titled, seg_audio, seg_final, fps,
                    pad_sec=seg_pad, sfx_events=seg_sfx_events, sfx_ducking=ducking,
                    sfx_lowpass_hz=seg_lp, voice_polish=voice_polish,
                )
                seg_audio_flags.append({
                    "ambient_mute": bool(seg.get("ambient_mute", False)),
                    "bgm_mute": bool(seg.get("bgm_mute", False)),
                    "tail_silence_sec": seg_tail_sil,
                    "speech_dur": seg_speech_dur,
                })
                unit_audio_paths.append(seg_audio)
                seg_bgm_override = resolve_optional_path(seg.get("bgm_path") or "", [clips_dir]) if seg.get("bgm_path") else bgm_path
                unit_bgm_paths.append(seg_bgm_override)
                unit_durations.append(seg_dur)
                assembled_units.append(seg_final)
                srt_entries.append((seg_text, seg_dur))

        # ---- FORMAT B: SHOT-BASED (cartoon series OR short-narration shots) ----
        else:
            for idx, shot in enumerate(episode.get("shots", [])):
                sid = shot["id"]
                mode = shot.get("mode", "t2v")
                s_am = am_shots.get(sid, {})
                t_dur = float(s_am.get("target_duration_sec", shot.get("duration_sec", 4.0)))
                shot_text = (shot.get("narration") or shot.get("dialogue") or "").strip()
                norm = tmp_dir / f"shot_{idx:03d}_{sid}.mp4"
                unit_count += 1

                shot_sfx_events = collect_visual_sfx_events(shot, 0.0, clips_dir, episode["episode_id"], rm_shots)
                total_sfx_events += len(shot_sfx_events)

                vf_scale = (
                    f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
                    f"crop={width}:{height},fps={fps},format=yuv420p"
                )

                # If shot is a rendered GPU clip that ALREADY has embedded audio (e.g. s2v / ltx25_av) and no extra SFX, preserve it!
                clip_cand = clips_dir / f"{sid}.mp4"
                shot_audio: Optional[Path] = None
                if mode not in ("kenburns", "stock") and clip_cand.exists() and has_audio_stream(clip_cand) and not shot_sfx_events:
                    run_ffmpeg([
                        ffmpeg, "-y", "-i", str(clip_cand),
                        "-vf", vf_scale,
                        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
                        str(norm),
                    ])
                    dur = probe_duration(norm, fallback=t_dur)
                else:
                    vid_only = tmp_dir / f"shot_{idx:03d}_v.mp4"
                    prepare_video_only_visual(
                        ffmpeg, shot, clips_dir, vid_only, t_dur, width, height, fps, rm_shots
                    )
                    if mode not in ("kenburns", "stock") and clip_cand.exists() and has_audio_stream(clip_cand):
                        shot_audio = clip_cand
                    else:
                        for cand_a in (
                            shot.get("audio_ref", ""),
                            s_am.get("audio_path", ""),
                            str(clips_dir / "audio" / f"{sid}.wav"),
                            str(ROOT / "outputs" / episode["episode_id"] / "audio" / f"{sid}.wav"),
                        ):
                            p = resolve_optional_path(cand_a, [clips_dir])
                            if p:
                                shot_audio = p
                                break
                    dur = sync_video_with_audio(
                        ffmpeg, vid_only, shot_audio, norm, fps,
                        pad_sec=pad_sec, sfx_events=shot_sfx_events, sfx_ducking=ducking,
                        voice_polish=voice_polish,
                    )

                unit_durations.append(dur)
                seg_audio_flags.append({"ambient_mute": False, "bgm_mute": False, "tail_silence_sec": 0.0})
                unit_audio_paths.append(shot_audio)
                unit_bgm_paths.append(bgm_path)
                assembled_units.append(norm)
                srt_entries.append((shot_text, dur))

        # Concatenate all normalized units (zero-reencode copy OR synchronized xfade/acrossfade)
        merged = tmp_dir / "master_merged.mp4"
        unit_starts, total_dur, eff_seg_xfade = concat_av_units_with_crossfade(
            ffmpeg, assembled_units, unit_durations, merged, tmp_dir, fps, crossfade_sec=seg_crossfade_sec,
        )

        ambient_mute_windows, bgm_mute_windows, total_silence_windows = compute_mute_and_silence_windows(
            unit_starts, unit_durations, seg_audio_flags,
        )

        unit_speech_durs = [
            float(f["speech_dur"]) if float(f.get("speech_dur", 0.0)) > 0.05 else None
            for f in seg_audio_flags
        ]
        srt_path = out_path.with_suffix(".srt")
        n_subs = write_chunked_srt(
            srt_entries, srt_path, max_words=sub_max_words,
            unit_starts=unit_starts, unit_speech_durs=unit_speech_durs,
            unit_audio_paths=unit_audio_paths,
            subtitle_align=subtitle_align,
            language=ep_language,
        )

        eff_bgm_path = build_chapter_bgm_bed(
            ffmpeg, unit_starts, unit_durations, unit_bgm_paths,
            tmp_dir / "bgm_chapters.wav", crossfade_sec=2.5,
        ) or bgm_path

        master_summary = apply_mastering_and_beds(
            ffmpeg, merged, out_path,
            ambient_path, ambient_vol,
            eff_bgm_path, bgm_vol,
            ducking=ducking, loudnorm=loudnorm,
            burn_srt_path=(srt_path if burn_subtitles else None),
            is_portrait=is_portrait,
            subtitle_margin_v=sub_margin_v,
            ambient_mute_windows=ambient_mute_windows,
            bgm_mute_windows=bgm_mute_windows,
            total_silence_windows=total_silence_windows,
            end_black_sec=end_black_sec,
            end_audio_fade_sec=end_audio_fade_sec,
            color_grade=color_grade,
            film_grain=film_grain,
        )
        if build_voice_polish_filter(voice_polish):
            master_summary = f"voice_polish={voice_polish}, {master_summary}"
        if eff_seg_xfade > 0.01:
            master_summary = f"seg_xfade={eff_seg_xfade:.2f}s, {master_summary}"

    fmt_tag = f"segments={len(episode['segments'])}, visuals={unit_count}" if episode.get("segments") else f"shots={unit_count}"
    print(
        f"ASSEMBLE OK: {out_path} ({fmt_tag}, {total_dur:.2f}s, {width}x{height}@{fps}fps, "
        f"sfx={total_sfx_events}, master=[{master_summary}]) | Subtitles: {srt_path} ({n_subs} cues)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
