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
    """Render smooth supersampled Ken Burns camera motion from a still image ($0 GPU)."""
    n_frames = max(12, int(round(max(0.5, duration_sec) * fps)))
    up_w, up_h = width * 2, height * 2

    if motion == "zoom_out":
        z_expr = f"1.14-0.14*on/{n_frames}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left":
        z_expr = "1.12"
        x_expr = f"(iw-iw/zoom)*(1-on/{n_frames})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_right":
        z_expr = "1.12"
        x_expr = f"(iw-iw/zoom)*(on/{n_frames})"
        y_expr = "ih/2-(ih/zoom/2)"
    else:  # zoom_in (default)
        z_expr = f"1.0+0.14*on/{n_frames}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    vf = (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={n_frames}:s={width}x{height}:fps={fps},"
        f"format=yuv420p"
    )
    run_ffmpeg([
        ffmpeg, "-y", "-i", str(image_path),
        "-vf", vf,
        "-frames:v", str(n_frames),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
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
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-an",
            str(out_mp4),
        ])
        run_ffmpeg(cmd)
        return out_mp4

    clip = clips_dir / f"{sid}.mp4"
    if not clip.exists():
        raise FileNotFoundError(f"Missing clip for visual '{sid}': {clip}")

    run_ffmpeg([
        ffmpeg, "-y", "-i", str(clip),
        "-vf", vf_scale,
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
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


def escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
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


def maybe_overlay_chapter_title(
    ffmpeg: str,
    in_mp4: Path,
    out_mp4: Path,
    title: str,
    fps: int,
    is_portrait: bool = False,
) -> Path:
    """Optionally draw a subtle documentary chapter title card on the first 3.2 seconds."""
    title = sanitize_overlay_title(title)
    if not title:
        return in_mp4
    safe_txt = escape_drawtext(title)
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

    if is_portrait:
        # Upper safe zone for YouTube Shorts (avoids bottom title/channel HUD)
        box_h = 68 if len(lines) == 1 else (40 * len(lines) + 28)
        fsize = 30 if len(lines) == 1 else 28
        parts = [f"drawbox=x=32:y=110:w=iw-64:h={box_h}:color=black@0.54:t=fill:enable='between(t,0.15,3.8)'"]
        for li, ln in enumerate(lines):
            y_pos = 128 + li * 40
            parts.append(
                f"drawtext=text='{escape_drawtext(ln)}'{font_opt}:fontcolor=white:fontsize={fsize}:"
                f"x=(w-text_w)/2:y={y_pos}:enable='between(t,0.15,3.8)'"
            )
        vf = ",".join(parts)
    else:
        box_h = 64 if len(lines) == 1 else (36 * len(lines) + 24)
        parts = [f"drawbox=x=40:y=ih-{box_h + 46}:w=iw-80:h={box_h}:color=black@0.48:t=fill:enable='between(t,0.3,3.5)'"]
        for li, ln in enumerate(lines):
            y_pos = (box_h + 28) - li * 36
            parts.append(
                f"drawtext=text='{escape_drawtext(ln)}'{font_opt}:fontcolor=white:fontsize=28:"
                f"x=64:y=ih-{y_pos}:enable='between(t,0.3,3.5)'"
            )
        vf = ",".join(parts)
    try:
        run_ffmpeg([
            ffmpeg, "-y", "-i", str(in_mp4),
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-an",
            str(out_mp4),
        ])
        return out_mp4
    except RuntimeError:
        # Fallback cleanly if ffmpeg build lacks libfreetype/drawtext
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

    filter_parts: List[str] = []
    if not sfx_list:
        filter_parts.append("[1:a]aformat=sample_rates=48000:channel_layouts=stereo,apad[aout]")
    else:
        sfx_labels: List[str] = []
        for idx, ev in enumerate(sfx_list):
            in_idx = 2 + idx
            cmd.extend(["-i", str(ev["path"])])
            adj_ms = max(0, int(round(float(ev["start_sec"]) * stretch * 1000)))
            chain = [f"[{in_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo"]
            if ev.get("frame_synced") and stretch > 1.01:
                chain.append(f"atempo={1.0 / stretch:.4f}")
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
                filter_parts.append("[1:a]aformat=sample_rates=48000:channel_layouts=stereo,apad,asplit=2[vo_main][vo_sfx_sc]")
                filter_parts.append(
                    "[sfx_bus][vo_sfx_sc]sidechaincompress=threshold=0.03:ratio=2.2:attack=80:release=350:makeup=1[sfx_out]"
                )
            else:
                filter_parts.append("[1:a]aformat=sample_rates=48000:channel_layouts=stereo,apad[vo_main]")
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


def sanitize_subtitle_text(text: str) -> str:
    """
    Replace AI-style em-dashes, en-dashes, and spaced hyphens with natural commas,
    while preserving standard grammatical compound hyphens (e.g. '4,500-year-old').
    """
    out = re.sub(r"\s+", " ", (text or "").strip())
    if not out:
        return ""
    # Replace em-dash / en-dash between words/clauses (not numeric ranges like 1914-1918)
    out = re.sub(r"(?<!\d)\s*[—–]\s*(?!\d)", ", ", out)
    # Replace spaced hyphen between clauses (' - ') with comma
    out = re.sub(r"\s+-\s+", ", ", out)
    # Clean any accidental duplicate punctuation/spaces
    out = re.sub(r",\s*,+", ", ", out)
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    return re.sub(r"\s+", " ", out).strip()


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


def write_chunked_srt(entries: List[Tuple[str, float]], srt_path: Path, max_words: int = 9) -> int:
    """Write phrase-chunked .srt using actual ffprobe durations for zero drift."""
    lines: List[str] = []
    t = 0.0
    idx = 1
    for text, dur in entries:
        chunks = chunk_subtitle_text(text, max_words=max_words)
        if chunks:
            margin = min(0.12, dur * 0.08)
            usable = max(0.3, dur - 2 * margin)
            total_chars = sum(max(1, len(c)) for c in chunks)
            cur = t + margin
            for c in chunks:
                span = usable * (max(1, len(c)) / total_chars)
                end = min(t + dur - 0.05, cur + span)
                lines.append(f"{idx}\n{format_srt_time(cur)} --> {format_srt_time(max(cur + 0.25, end))}\n{c}\n")
                idx += 1
                cur = end
        t += dur
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return idx - 1


def escape_subtitles_path(path: Path) -> str:
    """Escape file path for FFmpeg libass subtitles= filter on Windows & Linux."""
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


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
) -> str:
    """
    Mix ambient bed & BGM (with optional sidechaincompress ducking under narrator),
    apply YouTube -14 LUFS loudness normalization, and optionally burn in captions.
    """
    has_ambient = ambient_path is not None and ambient_path.exists()
    has_bgm = bgm_path is not None and bgm_path.exists()
    has_burn = burn_srt_path is not None and burn_srt_path.exists() and burn_srt_path.stat().st_size > 0

    if not has_ambient and not has_bgm and not loudnorm and not has_burn:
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
        filter_parts.append(
            f"[{input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={ambient_vol:.3f}[amb]"
        )
        mix_inputs.append("[amb]")
        tags.append(f"ambient={ambient_vol:.2f}")
        input_idx += 1

    if has_bgm:
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        filter_parts.append(
            f"[{input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={bgm_vol:.3f}[bgm_lvl]"
        )
        if ducking:
            filter_parts.append(
                "[bgm_lvl][vo_sc]sidechaincompress=threshold=0.025:ratio=4:attack=150:release=600:makeup=1[bgm_out]"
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

    merged_dur = probe_duration(merged_mp4, fallback=10.0)
    fade_chain = ""
    if merged_dur > 2.5:
        fade_out_start = max(0.5, merged_dur - 1.1)
        fade_chain = f",afade=t=in:st=0:d=0.45,afade=t=out:st={fade_out_start:.3f}:d=1.1"
        tags.append("afade")

    if loudnorm:
        filter_parts.append(f"{cur_audio}loudnorm=I=-14:TP=-1.5:LRA=11{fade_chain}[aout]")
        tags.append("loudnorm=-14LUFS")
    else:
        filter_parts.append(f"{cur_audio}alimiter=limit=0.95{fade_chain}[aout]")

    v_map = "0:v:0"
    v_codec_args = ["-c:v", "copy"]
    if has_burn and burn_srt_path is not None:
        esc_srt = escape_subtitles_path(burn_srt_path)
        if is_portrait:
            # Compact 1-2 line captions in 30-38% band (MarginV=86 on PlayResY=288 = 29.9%):
            # clears YouTube Shorts bottom UI (0-26%) while keeping center hero frame (40-85%) unobstructed
            style = (
                "FontName=Arial,FontSize=13,Bold=1,PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00000000,BorderStyle=1,Outline=1.8,Shadow=1,Alignment=2,MarginV=86,MarginL=16,MarginR=16"
            )
        else:
            style = (
                "FontName=Arial,FontSize=19,Bold=1,PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=24"
            )
        filter_parts.append(f"[0:v]subtitles=filename='{esc_srt}':force_style='{style}'[vout]")
        v_map = "[vout]"
        v_codec_args = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
        tags.append("burn_subs")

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
    parser.add_argument("--clips-dir", required=True, help="Directory containing rendered outputs / keyframes / audio")
    parser.add_argument("--out", required=True, help="Final output .mp4 path")
    parser.add_argument("--ambient", default="", help="Optional continuous ambient bed audio file override")
    parser.add_argument("--ambient-vol", type=float, default=None, help="Ambient bed volume multiplier")
    parser.add_argument("--bgm", default="", help="Optional BGM audio file override")
    parser.add_argument("--bgm-vol", type=float, default=None, help="BGM volume multiplier")
    parser.add_argument("--crossfade", type=float, default=None, help="Optional visual crossfade seconds between segment visuals")
    parser.add_argument("--no-ducking", action="store_true", help="Disable sidechaincompress BGM ducking")
    parser.add_argument("--no-loudnorm", action="store_true", help="Disable YouTube -14 LUFS loudness normalization")
    parser.add_argument("--burn-subtitles", action="store_true", help="Burn .srt subtitles into video (ideal for YouTube Shorts)")
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ERROR: ffmpeg not found on PATH.", file=sys.stderr)
        return 1

    episode = json.loads(Path(args.episode).read_text(encoding="utf-8"))
    clips_dir = Path(args.clips_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = episode.get("resolution", [1280, 720])
    is_portrait = int(height) > int(width)
    fps = int(episode.get("fps", 24))
    pad_sec = float(episode.get("audio_pad_sec", 0.35))
    crossfade_sec = args.crossfade if args.crossfade is not None else float(episode.get("crossfade_sec", 0.0))
    burn_subtitles = bool(args.burn_subtitles or episode.get("burn_subtitles", False))
    sub_max_words = int(episode.get("subtitle_max_words", 5 if is_portrait else 9))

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
    unit_count = 0
    total_sfx_events = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        assembled_units: List[Path] = []

        # ---- FORMAT A: DOCUMENTARY SEGMENTS (continuous narration + timed SFX across multi-clip B-roll) ----
        if episode.get("segments"):
            for s_idx, seg in enumerate(episode["segments"]):
                seg_id = seg["id"]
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
                )

                seg_final = tmp_dir / f"seg{s_idx:02d}_muxed.mp4"
                seg_dur = sync_video_with_audio(
                    ffmpeg, seg_vid_titled, seg_audio, seg_final, fps,
                    pad_sec=pad_sec, sfx_events=seg_sfx_events, sfx_ducking=ducking,
                )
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
                    shot_audio: Optional[Path] = None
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
                    )

                assembled_units.append(norm)
                srt_entries.append((shot_text, dur))

        # Concatenate all normalized units (all have identical 1280x720@24fps + 48kHz stereo AAC)
        concat_txt = tmp_dir / "master_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in assembled_units), encoding="utf-8")
        merged = tmp_dir / "master_merged.mp4"
        run_ffmpeg([
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy", str(merged),
        ])

        srt_path = out_path.with_suffix(".srt")
        n_subs = write_chunked_srt(srt_entries, srt_path, max_words=sub_max_words)

        master_summary = apply_mastering_and_beds(
            ffmpeg, merged, out_path,
            ambient_path, ambient_vol,
            bgm_path, bgm_vol,
            ducking=ducking, loudnorm=loudnorm,
            burn_srt_path=(srt_path if burn_subtitles else None),
            is_portrait=is_portrait,
        )

    total_dur = sum(d for _, d in srt_entries)
    fmt_tag = f"segments={len(episode['segments'])}, visuals={unit_count}" if episode.get("segments") else f"shots={unit_count}"
    print(
        f"ASSEMBLE OK: {out_path} ({fmt_tag}, {total_dur:.2f}s, {width}x{height}@{fps}fps, "
        f"sfx={total_sfx_events}, master=[{master_summary}]) | Subtitles: {srt_path} ({n_subs} cues)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
