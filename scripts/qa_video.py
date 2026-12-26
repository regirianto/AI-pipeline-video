#!/usr/bin/env python3
"""
Automated Local QA Gate, Visual Contact Sheet & 3-Thumbnail Exporter ($0 GPU).

Features:
  1. Technical & Loudness Audit: ffprobe resolution/FPS/duration + FFmpeg loudnorm
     measurement (Integrated LUFS, True Peak dBTP, LRA).
  2. Subtitle Audit: detects cue timestamp overlaps, em/en-dashes, and pause tag leaks.
  3. Visual Contact Sheet (4xN labeled PNG grid): extracts the mid-frame of every
     rendered shot (or approved keyframe PNG if --keyframes-only) so 50+ long-form
     shots can be QA-inspected in a single image.
  4. 3-Candidate YouTube Thumbnail Exporter (--thumbnails): selects 3 sharpest/highest-contrast
     hero frames (or explicit episode 'thumbnail_shots'), formats to 1280x720 (16:9) with
     subtle cinematic contrast & dark vignette for YouTube Studio negative-space text.

Usage:
  python scripts/qa_video.py --episode episodes/short04_venera13_venus.json --video outputs/short04_venera13_venus_final.mp4 --thumbnails
  python scripts/qa_video.py --episode episodes/short04_venera13_venus.json --keyframes-only
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageStat

ROOT = Path(__file__).resolve().parent.parent


def iter_visuals(episode: dict) -> List[Dict[str, Any]]:
    if episode.get("segments"):
        out: List[Dict[str, Any]] = []
        for seg in episode.get("segments", []):
            for vis in seg.get("visuals", []):
                out.append(vis)
        return out
    return list(episode.get("shots", []))


def probe_video_info(video_path: Path) -> Dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.exists():
        return {}
    res = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return {}
    data = json.loads(res.stdout)
    info: Dict[str, Any] = {
        "duration_sec": round(float((data.get("format") or {}).get("duration", 0.0) or 0.0), 3),
        "size_mb": round(int((data.get("format") or {}).get("size", 0) or 0) / (1024 * 1024), 2),
    }
    for st in data.get("streams", []):
        if st.get("codec_type") == "video":
            info["video_codec"] = st.get("codec_name")
            info["width"] = int(st.get("width", 0))
            info["height"] = int(st.get("height", 0))
            info["fps"] = st.get("r_frame_rate")
        elif st.get("codec_type") == "audio":
            info["audio_codec"] = st.get("codec_name")
    return info


def measure_image_luma(img_path: Path, is_portrait: bool = False) -> Dict[str, Any]:
    """Measure BT.709 luminance on opening frame to catch dark-void 0:00 swipe-away leaks."""
    if not img_path.exists():
        return {"exists": False}
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((320, 320))
    raw = im.tobytes()
    if not raw:
        return {"exists": True, "mean_luma": 0.0, "passed": False}
    lumas = [
        0.2126 * raw[i] + 0.7152 * raw[i + 1] + 0.0722 * raw[i + 2]
        for i in range(0, len(raw), 3)
    ]
    n = len(lumas)
    mean_luma = sum(lumas) / n
    dark_pct = (sum(1 for y in lumas if y < 25.0) / n) * 100.0
    bright_mid_pct = (sum(1 for y in lumas if y >= 60.0) / n) * 100.0
    min_luma = 65.0 if is_portrait else 50.0
    max_dark = 55.0 if is_portrait else 65.0
    passed = (mean_luma >= min_luma) and (dark_pct <= max_dark)
    return {
        "exists": True,
        "image": str(img_path.name),
        "mean_luma": round(mean_luma, 1),
        "dark_pct": round(dark_pct, 1),
        "bright_mid_pct": round(bright_mid_pct, 1),
        "thresholds": {"min_mean_luma": min_luma, "max_dark_pct": max_dark},
        "passed": passed,
    }


def measure_loudness(video_path: Path) -> Dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.exists():
        return {}
    res = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-i", str(video_path),
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.DOTALL)
    if not m:
        return {}
    try:
        raw = json.loads(m.group(0))
        return {
            "integrated_lufs": float(raw["input_i"]),
            "true_peak_dbtp": float(raw["input_tp"]),
            "lra": float(raw["input_lra"]),
        }
    except Exception:
        return {}


def _parse_srt_ms(ts: str) -> int:
    h, m, rest = ts.strip().split(":")
    s, ms = rest.split(",")
    return ((int(h) * 3600 + int(m) * 60 + int(s)) * 1000) + int(ms)


def audit_srt(srt_path: Path) -> Dict[str, Any]:
    if not srt_path.exists():
        return {"exists": False}
    txt = srt_path.read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\r?\n\r?\n+", txt.strip()) if b.strip()]
    overlaps: List[str] = []
    em_dash_cues: List[int] = []
    pause_leak_cues: List[int] = []
    prev_end = -1
    for i, blk in enumerate(blocks, 1):
        lines = blk.splitlines()
        if len(lines) < 3 or " --> " not in lines[1]:
            continue
        st_s, en_s = lines[1].split(" --> ", 1)
        st_ms, en_ms = _parse_srt_ms(st_s), _parse_srt_ms(en_s)
        if prev_end > st_ms:
            overlaps.append(f"cue {i - 1}->{i} ({prev_end}ms > {st_ms}ms)")
        prev_end = en_ms
        body = " ".join(lines[2:])
        if "—" in body or "–" in body:
            em_dash_cues.append(i)
        if re.search(r"\[\s*\d+(?:\.\d+)?s\s+pause", body, re.IGNORECASE):
            pause_leak_cues.append(i)
    return {
        "exists": True,
        "cue_count": len(blocks),
        "overlaps": overlaps,
        "em_dash_cues": em_dash_cues,
        "pause_leak_cues": pause_leak_cues,
        "clean": (not overlaps and not em_dash_cues and not pause_leak_cues),
    }


def _extract_mid_frame(ffmpeg: str, mp4_path: Path, out_png: Path) -> bool:
    info = probe_video_info(mp4_path)
    mid = max(0.1, float(info.get("duration_sec", 2.0)) * 0.5)
    res = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-ss", f"{mid:.3f}", "-i", str(mp4_path), "-frames:v", "1", str(out_png)],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and out_png.exists()


def _image_contrast_sharpness_score(img: Image.Image) -> float:
    gray = img.convert("L")
    contrast = ImageStat.Stat(gray).stddev[0]
    edges = gray.filter(ImageFilter.FIND_EDGES)
    sharpness = ImageStat.Stat(edges).mean[0]
    return float(contrast * 0.6 + sharpness * 1.4)


def build_contact_sheet(
    items: List[Tuple[str, str, Path]],
    out_png: Path,
    cols: int = 4,
    tile_w: int = 360,
    tile_h: int = 360,
) -> Optional[Path]:
    """Create a labeled cols x rows contact sheet PNG from [(shot_id, tag, img_path), ...]."""
    valid = [(sid, tag, p) for sid, tag, p in items if p.exists()]
    if not valid:
        return None
    label_h = 34
    pad = 10
    rows = math.ceil(len(valid) / cols)
    # Match tile aspect ratio to first image
    with Image.open(valid[0][2]) as sample:
        sw, sh = sample.size
    if sw > sh:
        tile_w, tile_h = 420, int(round(420 * sh / max(1, sw)))
    else:
        tile_h, tile_w = 420, int(round(420 * sw / max(1, sh)))

    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = pad + rows * (tile_h + label_h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)

    for idx, (sid, tag, img_p) in enumerate(valid):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + label_h + pad)
        with Image.open(img_p) as im:
            im_rgb = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            sheet.paste(im_rgb, (x0, y0))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + label_h], fill=(28, 30, 36))
        draw.text((x0 + 8, y0 + tile_h + 9), f"{idx + 1:02d}. {sid} [{tag}]"[:46], fill=(235, 232, 220))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def audit_thumbnail_mobile_legibility(img_path: Path) -> Dict[str, Any]:
    """Simulate a 160x90 mobile YouTube feed tile and verify brightness, contrast, and <2MB size."""
    if not img_path.exists():
        return {"exists": False, "passed": False}
    size_kb = round(img_path.stat().st_size / 1024.0, 1)
    with Image.open(img_path) as raw:
        small = raw.convert("RGB").resize((160, 90), Image.Resampling.LANCZOS)
        buf = small.tobytes()
        lumas = [
            0.2126 * buf[i] + 0.7152 * buf[i + 1] + 0.0722 * buf[i + 2]
            for i in range(0, len(buf), 3)
        ]
        n = max(1, len(lumas))
        mean_luma = sum(lumas) / n
        var = sum((y - mean_luma) ** 2 for y in lumas) / n
        contrast_std = math.sqrt(var)
    passed = (mean_luma >= 48.0) and (contrast_std >= 30.0) and (size_kb < 2048.0)
    return {
        "exists": True,
        "image": img_path.name,
        "mobile_size": "160x90",
        "mean_luma": round(mean_luma, 1),
        "contrast_std": round(contrast_std, 1),
        "size_kb": size_kb,
        "passed": passed,
    }


def _load_thumb_font(size: int, bold: bool = True):
    from PIL import ImageFont

    cands = (
        ("C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    )
    for fp in cands:
        if Path(fp).exists():
            return ImageFont.truetype(fp, max(16, int(size)))
    return ImageFont.load_default()


def _render_cover_1280x720(img_p: Path, contrast: float = 1.14, color: float = 1.08) -> Image.Image:
    tw, th = 1280, 720
    with Image.open(img_p) as im:
        rgb = im.convert("RGB")
        src_ratio = rgb.width / max(1, rgb.height)
        tgt_ratio = tw / th
        if src_ratio > tgt_ratio:
            new_w = int(round(rgb.height * tgt_ratio))
            left = (rgb.width - new_w) // 2
            cropped = rgb.crop((left, 0, left + new_w, rgb.height))
        else:
            new_h = int(round(rgb.width / tgt_ratio))
            top = (rgb.height - new_h) // 2
            cropped = rgb.crop((0, top, rgb.width, top + new_h))
        resized = cropped.resize((tw, th), Image.Resampling.LANCZOS)
        graded = ImageEnhance.Contrast(resized).enhance(contrast)
        return ImageEnhance.Color(graded).enhance(color)


def _apply_left_scrim(rgb: Image.Image, strength: float = 0.62) -> Image.Image:
    tw, th = rgb.size
    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    px = overlay.load()
    max_x = int(tw * 0.56)
    for x in range(max_x):
        a = int(255 * strength * ((1.0 - (x / max_x)) ** 1.35))
        for y in range(th):
            px[x, y] = (8, 10, 16, a)
    comp = Image.alpha_composite(rgb.convert("RGBA"), overlay)
    return comp.convert("RGB")


def export_ab_thumbnails(
    hero_image: Path,
    out_dir: Path,
    thumbnail_text: str,
    compare_pair: Optional[Tuple[str, str]] = None,
    alt_clean_image: Optional[Path] = None,
) -> Tuple[List[Path], List[Dict[str, Any]]]:
    """
    Export 3 distinct YouTube Studio 'Test & Compare' A/B/C thumbnails (1280x720 JPEG <2MB)
    and run the 160x90 mobile squint legibility gate on every variant:
      - Variant A: Bold stacked high-contrast 2-3 word hook typography on left scrim
      - Variant B: Expectation vs. Reality comparison stamp (e.g. '32 MIN LIMIT' -> '127 MIN ALIVE')
      - Variant C: Clean full-bleed curiosity frame (zero large text)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_text = re.sub(r"\s+", " ", (thumbnail_text or "").strip()).upper()
    saved: List[Path] = []
    audits: List[Dict[str, Any]] = []

    # --- Variant A: Bold Hero Contrast Typography ---
    base_a = _apply_left_scrim(_render_cover_1280x720(hero_image, contrast=1.15, color=1.08), strength=0.66)
    draw_a = ImageDraw.Draw(base_a)
    words_list = clean_text.split()
    lines_a = words_list if len(words_list) <= 3 else [" ".join(words_list[:2]), " ".join(words_list[2:])]
    f_big = _load_thumb_font(128 if len(lines_a) <= 2 else 104, bold=True)
    cy = 185 if len(lines_a) <= 2 else 145
    for idx, ln in enumerate(lines_a):
        fill_col = (248, 206, 98) if (idx == 0 and any(ch.isdigit() for ch in ln)) else (255, 250, 240)
        draw_a.text((64 + 5, cy + 5), ln, font=f_big, fill=(10, 12, 16))
        draw_a.text((64, cy), ln, font=f_big, fill=fill_col)
        cy += int(140 if len(lines_a) <= 2 else 118)
    path_a = out_dir / "thumb_A_hero_contrast.jpg"
    base_a.save(path_a, format="JPEG", quality=93, optimize=True)
    saved.append(path_a)
    audits.append(audit_thumbnail_mobile_legibility(path_a))

    # --- Variant B: Expectation vs. Reality Comparison Stamp ---
    base_b = _apply_left_scrim(_render_cover_1280x720(hero_image, contrast=1.14, color=1.06), strength=0.70)
    draw_b = ImageDraw.Draw(base_b)
    top_lbl, bot_lbl = compare_pair if compare_pair else ("EXPECTED: FAIL", clean_text or "OUTLIVED ALL")
    top_lbl, bot_lbl = top_lbl.upper().strip(), bot_lbl.upper().strip()
    f_kicker = _load_thumb_font(44, bold=False)
    f_main = _load_thumb_font(104, bold=True)
    # Top muted/strikethrough expectation pill (auto-sized to text so it never crowds hero subject)
    tb = draw_b.textbbox((0, 0), top_lbl, font=f_kicker)
    pill_w = min(480, max(260, (tb[2] - tb[0]) + 48))
    draw_b.rounded_rectangle([58, 178, 58 + pill_w, 252], radius=10, fill=(24, 28, 38), outline=(214, 86, 74), width=3)
    draw_b.text((80, 190), top_lbl, font=f_kicker, fill=(224, 150, 142))
    draw_b.line([(72, 215), (58 + pill_w - 16, 215)], fill=(214, 86, 74), width=5)
    # Bottom high-contrast reality callout
    draw_b.rectangle([58, 290, 74, 520], fill=(248, 206, 98))
    bot_lines = bot_lbl.split()
    if len(bot_lines) > 2:
        bot_lines = [" ".join(bot_lines[:2]), " ".join(bot_lines[2:])]
    by = 294
    for idx, bln in enumerate(bot_lines):
        col = (248, 206, 98) if idx == 0 else (255, 250, 240)
        draw_b.text((98 + 4, by + 4), bln, font=f_main, fill=(10, 12, 16))
        draw_b.text((98, by), bln, font=f_main, fill=col)
        by += 116
    path_b = out_dir / "thumb_B_expect_vs_reality.jpg"
    base_b.save(path_b, format="JPEG", quality=93, optimize=True)
    saved.append(path_b)
    audits.append(audit_thumbnail_mobile_legibility(path_b))

    # --- Variant C: Clean Full-Bleed Curiosity Frame ---
    clean_src = alt_clean_image if (alt_clean_image and alt_clean_image.exists()) else hero_image
    base_c = _render_cover_1280x720(clean_src, contrast=1.18, color=1.10)
    path_c = out_dir / "thumb_C_clean_curiosity.jpg"
    base_c.save(path_c, format="JPEG", quality=93, optimize=True)
    saved.append(path_c)
    audits.append(audit_thumbnail_mobile_legibility(path_c))

    return saved, audits


def export_thumbnails(
    items: List[Tuple[str, str, Path]],
    out_dir: Path,
    preferred_shots: Optional[List[str]] = None,
    count: int = 3,
    thumbnail_text: str = "",
    compare_pair: Optional[Tuple[str, str]] = None,
) -> List[Path]:
    """Export 3 high-contrast 1280x720 (16:9) YouTube thumbnail candidates (or 3-way A/B/C pack if thumbnail_text is set)."""
    valid = [(sid, p) for sid, _tag, p in items if p.exists()]
    if not valid:
        return []

    chosen: List[Tuple[str, Path]] = []
    if preferred_shots:
        by_id = {sid: p for sid, p in valid}
        for ps in preferred_shots:
            if ps in by_id:
                chosen.append((ps, by_id[ps]))
    if len(chosen) < count:
        scored: List[Tuple[float, str, Path]] = []
        used = {sid for sid, _ in chosen}
        for sid, p in valid:
            if sid in used:
                continue
            with Image.open(p) as im:
                sc = _image_contrast_sharpness_score(im)
            scored.append((sc, sid, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _sc, sid, p in scored[: max(0, count - len(chosen))]:
            chosen.append((sid, p))

    if (thumbnail_text or "").strip() and chosen:
        hero_p = chosen[0][1]
        alt_p = chosen[1][1] if len(chosen) > 1 else hero_p
        ab_paths, _audits = export_ab_thumbnails(
            hero_p, out_dir, thumbnail_text=thumbnail_text, compare_pair=compare_pair, alt_clean_image=alt_p,
        )
        return ab_paths

    out_dir.mkdir(parents=True, exist_ok=True)
    tw, th = 1280, 720
    # Precompute subtle cinematic dark vignette mask
    vignette = Image.new("L", (tw, th), 255)
    vpix = vignette.load()
    cx, cy = tw * 0.56, th * 0.50
    max_d = math.hypot(tw * 0.65, th * 0.65)
    for y in range(th):
        dy = y - cy
        for x in range(tw):
            d = math.hypot(x - cx, dy) / max_d
            # Slightly darker left side for YouTube Studio title text negative space
            left_darken = 0.78 if x < tw * 0.35 else 1.0
            factor = max(0.35, min(1.0, (1.0 - 0.52 * (d ** 2)) * left_darken))
            vpix[x, y] = int(255 * factor)

    saved: List[Path] = []
    for idx, (sid, img_p) in enumerate(chosen[:count], 1):
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            # Cover-crop to 16:9 (1280x720)
            src_ratio = rgb.width / max(1, rgb.height)
            tgt_ratio = tw / th
            if src_ratio > tgt_ratio:
                new_w = int(round(rgb.height * tgt_ratio))
                left = (rgb.width - new_w) // 2
                cropped = rgb.crop((left, 0, left + new_w, rgb.height))
            else:
                new_h = int(round(rgb.width / tgt_ratio))
                top = (rgb.height - new_h) // 2
                cropped = rgb.crop((0, top, rgb.width, top + new_h))
            resized = cropped.resize((tw, th), Image.Resampling.LANCZOS)
            graded = ImageEnhance.Contrast(resized).enhance(1.12)
            graded = ImageEnhance.Color(graded).enhance(1.06)
            dark_bg = Image.new("RGB", (tw, th), (6, 7, 10))
            final = Image.composite(graded, dark_bg, vignette)
            dest = out_dir / f"thumb_{idx:02d}_{sid}.png"
            final.save(dest)
            saved.append(dest)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated Local QA Gate, Contact Sheet & Thumbnail Exporter ($0)")
    parser.add_argument("--episode", required=True, help="Path to episode JSON")
    parser.add_argument("--video", default="", help="Optional path to assembled final MP4")
    parser.add_argument("--clips-dir", default="", help="Optional episode output directory (defaults to outputs/<episode_id>)")
    parser.add_argument("--keyframes-only", action="store_true", help="Build contact sheet from keyframes/*.png instead of rendered MP4s")
    parser.add_argument("--thumbnails", action="store_true", help="Export 3 high-CTR 1280x720 YouTube thumbnail candidates")
    args = parser.parse_args()

    ep_path = Path(args.episode)
    episode = json.loads(ep_path.read_text(encoding="utf-8"))
    ep_id = episode["episode_id"]
    clips_dir = Path(args.clips_dir) if args.clips_dir else (ROOT / "outputs" / ep_id)
    ffmpeg = shutil.which("ffmpeg")

    report: Dict[str, Any] = {"episode_id": ep_id}
    vid_arg = args.video
    if not vid_arg and not args.keyframes_only:
        default_final = clips_dir / "final" / f"{ep_id}_final.mp4"
        if default_final.is_file():
            vid_arg = str(default_final)
    if vid_arg:
        vid_path = Path(vid_arg)
        report["video"] = probe_video_info(vid_path)
        report["loudness"] = measure_loudness(vid_path)
        report["srt"] = audit_srt(vid_path.with_suffix(".srt"))

    visuals = iter_visuals(episode)
    sheet_items: List[Tuple[str, str, Path]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for vis in visuals:
            sid = vis["id"]
            tag = f"{vis.get('mode', '?')}/{vis.get('quality_tier', episode.get('quality_tier', 'pro'))}"
            kf_p = clips_dir / "keyframes" / f"{sid}_keyframe.png"
            mp4_p = clips_dir / f"{sid}.mp4"
            if args.keyframes_only or not mp4_p.exists() or not ffmpeg:
                if kf_p.exists():
                    sheet_items.append((sid, "kf", kf_p))
            else:
                mid_png = tmp_dir / f"{sid}_mid.png"
                if _extract_mid_frame(ffmpeg, mp4_p, mid_png):
                    sheet_items.append((sid, tag, mid_png))
                elif kf_p.exists():
                    sheet_items.append((sid, "kf", kf_p))

        sheet_name = "qa_keyframes_sheet.png" if args.keyframes_only else "qa_contact_sheet.png"
        sheet_out = build_contact_sheet(sheet_items, clips_dir / sheet_name)
        if sheet_out:
            report["contact_sheet"] = str(sheet_out)

        if sheet_items:
            w_res, h_res = episode.get("resolution", [1920, 1080])
            is_port = int(h_res) > int(w_res)
            report["opening_frame_luma"] = measure_image_luma(sheet_items[0][2], is_portrait=is_port)

        if args.thumbnails and sheet_items:
            raw_pair = episode.get("thumbnail_compare_pair")
            cmp_pair = (
                (str(raw_pair[0]), str(raw_pair[1]))
                if isinstance(raw_pair, list) and len(raw_pair) == 2
                else None
            )
            thumbs = export_thumbnails(
                sheet_items,
                clips_dir / "thumbnails",
                preferred_shots=episode.get("thumbnail_shots"),
                count=3,
                thumbnail_text=str(episode.get("thumbnail_text") or ""),
                compare_pair=cmp_pair,
            )
            report["thumbnails"] = [str(t) for t in thumbs]
            report["thumbnail_mobile_audits"] = [audit_thumbnail_mobile_legibility(t) for t in thumbs]

    report_path = clips_dir / "qa_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
