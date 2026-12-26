#!/usr/bin/env python3
"""
Procedural $0 Documentary Motion-Graphics Engine (Pillow -> FFmpeg 24fps).

Renders broadcast-grade animated telemetry diagrams in the Uncharted Time visual
language (deep obsidian, warm champagne #E8DFC8, amber #E59A3C, soft slate)
at 1080p (16:9 or 9:16) with zero GPU cost and zero AI text gibberish.

Supported templates (vis["graphic"]["template"]):
  1. "altitude_profile" : Animated vertical atmospheric/depth descent gauge
  2. "comparison_bars"  : Staggered animated horizontal telemetry bar comparison
  3. "mission_timeline" : Animated horizontal historical chronology track
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

BG_BASE = (10, 14, 20)
GRID_COLOR = (28, 36, 48)
BORDER_SUBTLE = (72, 82, 96)
CHAMPAGNE = (232, 223, 200)
AMBER = (229, 154, 60)
DANGER_RED = (214, 86, 74)
SLATE_TEXT = (178, 189, 204)
WHITE_SOFT = (242, 245, 249)
PANEL_DARK = (16, 22, 31)
BAR_TRACK = (30, 38, 50)


def _ease_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - x) ** 3


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    px = max(10, int(round(size)))
    cands = (
        (
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
        if bold
        else (
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
    )
    for fp in cands:
        if Path(fp).exists():
            return ImageFont.truetype(fp, px)
    return ImageFont.load_default()


def _parse_accent(name: str) -> Tuple[int, int, int]:
    key = str(name or "").strip().lower()
    if key in ("amber", "gold", "highlight", "record", "venus"):
        return AMBER
    if key in ("danger", "red", "fail", "crushed", "warning"):
        return DANGER_RED
    if key in ("cyan", "ice", "ocean", "blue"):
        return (104, 188, 224)
    if key in ("muted", "slate", "gray", "grey"):
        return (116, 130, 148)
    return CHAMPAGNE


def _build_base_canvas(
    width: int,
    height: int,
    bg_image_path: Optional[Path] = None,
) -> Image.Image:
    """Create dark documentary canvas with subtle telemetry grid & optional dimmed background image."""
    if bg_image_path and bg_image_path.is_file():
        with Image.open(bg_image_path) as raw:
            rgb = raw.convert("RGB")
            src_ratio = rgb.width / max(1, rgb.height)
            tgt_ratio = width / max(1, height)
            if src_ratio > tgt_ratio:
                nw = int(round(rgb.height * tgt_ratio))
                left = (rgb.width - nw) // 2
                rgb = rgb.crop((left, 0, left + nw, rgb.height))
            else:
                nh = int(round(rgb.width / tgt_ratio))
                top = (rgb.height - nh) // 2
                rgb = rgb.crop((0, top, rgb.width, top + nh))
            bg = rgb.resize((width, height), Image.Resampling.LANCZOS)
            bg = bg.filter(ImageFilter.GaussianBlur(radius=max(3, int(width * 0.004))))
            dark = Image.new("RGB", (width, height), BG_BASE)
            canvas = Image.blend(bg, dark, 0.80)
    else:
        canvas = Image.new("RGB", (width, height), BG_BASE)

    draw = ImageDraw.Draw(canvas)
    step = max(48, int(round(min(width, height) / 14)))
    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=GRID_COLOR, width=1)
    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=GRID_COLOR, width=1)

    # Outer documentary framing hairline
    pad = max(24, int(round(min(width, height) * 0.032)))
    draw.rectangle([pad, pad, width - pad, height - pad], outline=(46, 56, 70), width=1)
    return canvas


def _draw_header(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    kicker: str,
    title: str,
    subtitle: str,
    sc: float,
    is_portrait: bool,
) -> int:
    """Draw top telemetry header and return y-coordinate where diagram body begins."""
    left_x = int(round(76 * sc)) if not is_portrait else int(round(68 * sc))
    top_y = int(round(74 * sc)) if not is_portrait else int(round(290 * sc))
    f_kicker = _load_font(22 * sc, bold=True)
    f_title = _load_font((44 if not is_portrait else 38) * sc, bold=True)
    f_sub = _load_font(23 * sc, bold=False)

    cy = top_y
    if kicker:
        draw.rectangle(
            [left_x, cy + int(4 * sc), left_x + int(6 * sc), cy + int(26 * sc)],
            fill=AMBER,
        )
        draw.text((left_x + int(18 * sc), cy), kicker.upper(), font=f_kicker, fill=CHAMPAGNE)
        cy += int(38 * sc)
    if title:
        draw.text((left_x, cy), title, font=f_title, fill=WHITE_SOFT)
        cy += int((58 if not is_portrait else 50) * sc)
    if subtitle:
        draw.text((left_x, cy), subtitle, font=f_sub, fill=SLATE_TEXT)
        cy += int(38 * sc)

    rule_y = cy + int(10 * sc)
    draw.line([(left_x, rule_y), (width - left_x, rule_y)], fill=(64, 74, 88), width=2)
    return rule_y + int(34 * sc)


def _draw_comparison_bars_frame(
    base: Image.Image,
    cfg: Dict[str, Any],
    progress: float,
) -> Image.Image:
    im = base.copy()
    w, h = im.size
    is_portrait = h > w
    sc = (w / 1080.0) if is_portrait else (w / 1920.0)
    draw = ImageDraw.Draw(im)

    body_y = _draw_header(
        draw, w, h,
        str(cfg.get("kicker") or "TELEMETRY COMPARISON"),
        str(cfg.get("title") or "SURFACE SURVIVAL COMPARISON"),
        str(cfg.get("subtitle") or ""),
        sc, is_portrait,
    )

    items: List[Dict[str, Any]] = list(cfg.get("items") or [])
    if not items:
        return im
    max_val = float(cfg.get("max_value") or max(float(it.get("value", 1.0)) for it in items) or 1.0)
    unit = str(cfg.get("unit") or "").strip()

    left_x = int(round((68 if is_portrait else 88) * sc))
    right_x = w - left_x
    bottom_limit = h - int(round((280 if is_portrait else 110) * sc))
    avail_h = max(180, bottom_limit - body_y)
    row_h = min(int(round(118 * sc)), int(avail_h / max(1, len(items))))
    bar_h = max(24, int(round(row_h * 0.36)))

    f_label = _load_font((24 if not is_portrait else 22) * sc, bold=True)
    f_note = _load_font(19 * sc, bold=False)
    f_val = _load_font((28 if not is_portrait else 24) * sc, bold=True)

    label_col_w = int(round((390 if not is_portrait else 0) * sc))
    bar_x0 = left_x + label_col_w
    bar_max_w = max(200, (right_x - bar_x0) - int(round(190 * sc)))

    for idx, it in enumerate(items):
        stagger_start = idx * 0.11
        local_p = _ease_out_cubic((progress - stagger_start) / max(0.25, 0.55))
        if local_p <= 0.001:
            continue

        ry = body_y + idx * row_h
        lbl = str(it.get("label") or f"Item {idx + 1}")
        note = str(it.get("note") or "")
        val = float(it.get("value", 0.0))
        val_txt = str(it.get("value_label") or (f"{val:g} {unit}".strip()))
        color = _parse_accent(str(it.get("accent") or ("amber" if it.get("highlight") else "champagne")))

        if is_portrait:
            draw.text((left_x, ry), lbl, font=f_label, fill=WHITE_SOFT)
            by = ry + int(round(34 * sc))
            bx = left_x
            bw_max = max(180, (right_x - left_x) - int(round(150 * sc)))
        else:
            draw.text((left_x, ry + int(round(4 * sc))), lbl, font=f_label, fill=WHITE_SOFT)
            if note:
                draw.text((left_x, ry + int(round(36 * sc))), note, font=f_note, fill=SLATE_TEXT)
            by = ry + int(round(12 * sc))
            bx = bar_x0
            bw_max = bar_max_w

        # Background track
        draw.rounded_rectangle(
            [bx, by, bx + bw_max, by + bar_h],
            radius=int(round(6 * sc)),
            fill=BAR_TRACK,
            outline=(48, 58, 72),
            width=1,
        )
        fill_w = max(int(round(10 * sc)), int(round(bw_max * min(1.0, val / max_val) * local_p)))
        draw.rounded_rectangle(
            [bx, by, bx + fill_w, by + bar_h],
            radius=int(round(6 * sc)),
            fill=color,
        )
        # Value text tracks right edge of bar
        cur_val_num = val * local_p
        if it.get("value_label") and local_p >= 0.96:
            disp_val = val_txt
        else:
            disp_val = f"{int(round(cur_val_num))} {unit}".strip() if val >= 10 else f"{cur_val_num:.1f} {unit}".strip()
        draw.text(
            (bx + fill_w + int(round(16 * sc)), by + int(round(2 * sc))),
            disp_val,
            font=f_val,
            fill=color if it.get("highlight") else CHAMPAGNE,
        )

    footer = str(cfg.get("footer") or "").strip()
    if footer:
        f_foot = _load_font(19 * sc, bold=False)
        draw.text((left_x, h - int(round((110 if is_portrait else 66) * sc))), footer, font=f_foot, fill=SLATE_TEXT)
    return im


def _draw_altitude_profile_frame(
    base: Image.Image,
    cfg: Dict[str, Any],
    progress: float,
) -> Image.Image:
    im = base.copy()
    w, h = im.size
    is_portrait = h > w
    sc = (w / 1080.0) if is_portrait else (w / 1920.0)
    draw = ImageDraw.Draw(im)

    body_y = _draw_header(
        draw, w, h,
        str(cfg.get("kicker") or "ATMOSPHERIC DESCENT PROFILE"),
        str(cfg.get("title") or "ALTITUDE VS PRESSURE"),
        str(cfg.get("subtitle") or ""),
        sc, is_portrait,
    )

    layers: List[Dict[str, Any]] = list(cfg.get("milestones") or [])
    if not layers:
        return im

    left_x = int(round((68 if is_portrait else 96) * sc))
    axis_x = left_x + int(round((150 if is_portrait else 240) * sc))
    top_y = body_y + int(round(24 * sc))
    bot_y = h - int(round((220 if is_portrait else 110) * sc))
    axis_h = max(240, bot_y - top_y)

    # Vertical atmospheric pressure gradient band behind axis
    band_w = int(round(16 * sc))
    draw.rounded_rectangle(
        [axis_x - band_w // 2, top_y, axis_x + band_w // 2, bot_y],
        radius=band_w // 2,
        fill=BAR_TRACK,
        outline=(56, 68, 84),
        width=1,
    )

    # Animated probe descent progress
    desc_p = _ease_out_cubic(min(1.0, progress / 0.82))
    probe_y = int(round(top_y + axis_h * desc_p))
    draw.rounded_rectangle(
        [axis_x - band_w // 2, top_y, axis_x + band_w // 2, max(top_y + 4, probe_y)],
        radius=band_w // 2,
        fill=AMBER,
    )

    f_alt = _load_font((24 if not is_portrait else 20) * sc, bold=True)
    f_lbl = _load_font((28 if not is_portrait else 23) * sc, bold=True)
    f_det = _load_font((21 if not is_portrait else 18) * sc, bold=False)

    n = len(layers)
    for idx, m in enumerate(layers):
        frac = float(m.get("position", idx / max(1, n - 1)))
        my = int(round(top_y + axis_h * max(0.0, min(1.0, frac))))
        active = desc_p >= (frac - 0.04)
        col = _parse_accent(str(m.get("accent") or ("danger" if m.get("danger") else "champagne")))
        node_col = col if active else (70, 82, 98)

        # Altitude tag on left of axis
        alt_txt = str(m.get("altitude") or "")
        draw.text((left_x, my - int(round(14 * sc))), alt_txt, font=f_alt, fill=node_col)

        # Horizontal leader line + node circle
        r = int(round((11 if active else 8) * sc))
        draw.line([(axis_x + band_w, my), (axis_x + int(round(56 * sc)), my)], fill=node_col, width=2)
        draw.ellipse([axis_x - r, my - r, axis_x + r, my + r], fill=node_col, outline=BG_BASE, width=2)

        # Card on right of axis
        cx0 = axis_x + int(round(68 * sc))
        cx1 = w - left_x
        card_h = int(round((78 if not is_portrait else 72) * sc))
        cy0 = my - card_h // 2
        if active:
            draw.rounded_rectangle(
                [cx0, cy0, cx1, cy0 + card_h],
                radius=int(round(8 * sc)),
                fill=PANEL_DARK,
                outline=col,
                width=2,
            )
            draw.rectangle([cx0, cy0 + int(6 * sc), cx0 + int(6 * sc), cy0 + card_h - int(6 * sc)], fill=col)
            draw.text((cx0 + int(22 * sc), cy0 + int(10 * sc)), str(m.get("label") or ""), font=f_lbl, fill=WHITE_SOFT)
            if m.get("detail"):
                draw.text((cx0 + int(22 * sc), cy0 + int(44 * sc)), str(m.get("detail")), font=f_det, fill=SLATE_TEXT)

    # Glowing probe reticle dot at current descent position
    pr = int(round(14 * sc))
    draw.ellipse([axis_x - pr, probe_y - pr, axis_x + pr, probe_y + pr], fill=WHITE_SOFT, outline=AMBER, width=4)
    return im


def _draw_mission_timeline_frame(
    base: Image.Image,
    cfg: Dict[str, Any],
    progress: float,
) -> Image.Image:
    im = base.copy()
    w, h = im.size
    is_portrait = h > w
    sc = (w / 1080.0) if is_portrait else (w / 1920.0)
    draw = ImageDraw.Draw(im)

    body_y = _draw_header(
        draw, w, h,
        str(cfg.get("kicker") or "MISSION CHRONOLOGY"),
        str(cfg.get("title") or "TIMELINE"),
        str(cfg.get("subtitle") or ""),
        sc, is_portrait,
    )

    events: List[Dict[str, Any]] = list(cfg.get("events") or [])
    if not events:
        return im

    left_x = int(round((76 if is_portrait else 110) * sc))
    right_x = w - left_x
    mid_y = int(round(body_y + (h - body_y - int(100 * sc)) * 0.50))
    span_w = max(240, right_x - left_x)

    # Main track line
    draw.line([(left_x, mid_y), (right_x, mid_y)], fill=(58, 70, 86), width=int(round(5 * sc)))
    sweep_p = _ease_out_cubic(min(1.0, progress / 0.85))
    cur_x = int(round(left_x + span_w * sweep_p))
    draw.line([(left_x, mid_y), (cur_x, mid_y)], fill=AMBER, width=int(round(6 * sc)))

    f_year = _load_font((26 if not is_portrait else 22) * sc, bold=True)
    f_name = _load_font((23 if not is_portrait else 20) * sc, bold=True)
    f_stat = _load_font((18 if not is_portrait else 16) * sc, bold=False)

    n = len(events)
    for idx, ev in enumerate(events):
        frac = idx / max(1, n - 1) if n > 1 else 0.5
        ex = int(round(left_x + span_w * frac))
        active = sweep_p >= (frac - 0.04)
        col = _parse_accent(str(ev.get("accent") or ("amber" if ev.get("highlight") else "champagne")))
        node_col = col if active else (68, 78, 92)

        r = int(round((12 if active else 8) * sc))
        draw.ellipse([ex - r, mid_y - r, ex + r, mid_y + r], fill=node_col, outline=BG_BASE, width=3)

        if not active:
            continue

        above = (idx % 2 == 0)
        stem_h = int(round((68 if not is_portrait else 78) * sc))
        card_w = min(int(round(275 * sc)), max(int(round(180 * sc)), int(span_w / max(2, n - 1) * 1.15)))
        card_h = int(round(124 * sc))
        cx0 = max(left_x - int(20 * sc), min(right_x - card_w + int(20 * sc), ex - card_w // 2))
        if above:
            stem_end = mid_y - stem_h
            cy0 = stem_end - card_h
            draw.line([(ex, mid_y - r), (ex, stem_end)], fill=col, width=2)
        else:
            stem_end = mid_y + stem_h
            cy0 = stem_end
            draw.line([(ex, mid_y + r), (ex, stem_end)], fill=col, width=2)

        draw.rounded_rectangle(
            [cx0, cy0, cx0 + card_w, cy0 + card_h],
            radius=int(round(8 * sc)),
            fill=PANEL_DARK,
            outline=col,
            width=2,
        )
        draw.text((cx0 + int(14 * sc), cy0 + int(10 * sc)), str(ev.get("year") or ""), font=f_year, fill=col)
        draw.text((cx0 + int(14 * sc), cy0 + int(44 * sc)), str(ev.get("label") or ""), font=f_name, fill=WHITE_SOFT)
        if ev.get("detail"):
            draw.text((cx0 + int(14 * sc), cy0 + int(78 * sc)), str(ev.get("detail")), font=f_stat, fill=SLATE_TEXT)

    return im


def render_graphic_clip(
    ffmpeg: str,
    graphic_cfg: Dict[str, Any],
    out_mp4: Path,
    duration_sec: float,
    width: int,
    height: int,
    fps: int = 24,
    bg_image_path: Optional[Path] = None,
    preview_png: Optional[Path] = None,
) -> Path:
    """Render an animated documentary motion-graphics MP4 clip locally at $0 GPU cost."""
    template = str(graphic_cfg.get("template") or "comparison_bars").strip().lower()
    renderer_map = {
        "comparison_bars": _draw_comparison_bars_frame,
        "altitude_profile": _draw_altitude_profile_frame,
        "mission_timeline": _draw_mission_timeline_frame,
    }
    renderer = renderer_map.get(template, _draw_comparison_bars_frame)
    base = _build_base_canvas(width, height, bg_image_path=bg_image_path)

    n_frames = max(12, int(round(max(1.0, float(duration_sec)) * int(fps))))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "15",
        "-pix_fmt", "yuv420p", "-an",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    preview_idx = int(round(n_frames * 0.85))
    try:
        for i in range(n_frames):
            progress = i / max(1, n_frames - 1)
            frame = renderer(base, graphic_cfg, progress)
            if preview_png is not None and i == preview_idx:
                preview_png.parent.mkdir(parents=True, exist_ok=True)
                frame.save(preview_png)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg graphic render failed (code {rc}):\n{stderr[-800:]}")
    except Exception:
        proc.kill()
        if proc.stderr:
            proc.stderr.close()
        raise
    return out_mp4
