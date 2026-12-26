"""Unit tests for the 5 $0 Views Growth Pipeline Upgrades (Ken Burns momentum, motion graphics, A/B/C thumbnails, Shorts loop/CTA, outlier collector)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import assemble_video  # noqa: E402
import collect_niche_outliers  # noqa: E402
import generate_audio  # noqa: E402
import preflight_qa  # noqa: E402
import qa_video  # noqa: E402
import render_infographics  # noqa: E402
import run_episode  # noqa: E402
import vast_manager  # noqa: E402


class TestViewsGrowthUpgrades(unittest.TestCase):
    def test_kenburns_continuous_momentum_moves_immediately_after_cut(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_img = td_path / "pattern.png"
            # High-frequency checkerboard/stripe pattern to measure real motion on frame 0 vs frame 12
            im = Image.new("RGB", (1280, 720), (30, 40, 60))
            px = im.load()
            for y in range(720):
                for x in range(1280):
                    if ((x // 24) + (y // 24)) % 2 == 0:
                        px[x, y] = (220, 175, 90)
            im.save(src_img)

            out_mp4 = td_path / "kb_momentum.mp4"
            assemble_video.render_kenburns(
                "ffmpeg", src_img, out_mp4, duration_sec=6.0, width=640, height=360, fps=24, motion="pan_left_zoom_in"
            )
            self.assertTrue(out_mp4.is_file())
            f0 = td_path / "f0.png"
            f12 = td_path / "f12.png"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(out_mp4), "-vf", "select=eq(n\\,0)", "-vframes", "1", str(f0)],
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(out_mp4), "-vf", "select=eq(n\\,12)", "-vframes", "1", str(f12)],
                check=True,
            )
            with Image.open(f0) as im0, Image.open(f12) as im12:
                diff = ImageChops.difference(im0.convert("RGB"), im12.convert("RGB"))
                mean_diff = sum(ImageStat.Stat(diff).mean) / 3.0
            # Continuous momentum guarantees visible motion within the first 0.5 seconds (12 frames)
            self.assertGreater(mean_diff, 4.0)

    def test_procedural_motion_graphics_all_three_templates_and_zero_gpu(self) -> None:
        self.assertIn("graphic", run_episode.VALID_MODES)
        self.assertEqual(generate_audio.engine_for_mode("graphic", "wan22"), "local_ffmpeg")
        self.assertEqual(vast_manager.compute_required_modes(
            {"episode_id": "g_test", "segments": [{"id": "s1", "visuals": [{"id": "v1", "mode": "graphic"}]}]},
            stage="all",
        ), [])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            specs = [
                (
                    "bars.mp4",
                    {
                        "template": "comparison_bars",
                        "title": "TEST BARS",
                        "unit": "MIN",
                        "items": [
                            {"label": "Limit", "value": 32, "accent": "danger"},
                            {"label": "Actual", "value": 127, "accent": "amber", "highlight": True},
                        ],
                    },
                ),
                (
                    "alt.mp4",
                    {
                        "template": "altitude_profile",
                        "title": "TEST ALTITUDE",
                        "milestones": [
                            {"position": 0.1, "altitude": "30 MI", "label": "Top", "detail": "Clouds"},
                            {"position": 0.9, "altitude": "0 MI", "label": "Floor", "detail": "855F", "danger": True},
                        ],
                    },
                ),
                (
                    "time.mp4",
                    {
                        "template": "mission_timeline",
                        "title": "TEST TIMELINE",
                        "events": [
                            {"year": "1967", "label": "Venera 4", "detail": "Crushed"},
                            {"year": "1982", "label": "Venera 13", "detail": "127 min", "highlight": True},
                        ],
                    },
                ),
            ]
            for fname, cfg in specs:
                out_p = td_path / fname
                prev_p = td_path / f"{fname}.png"
                render_infographics.render_graphic_clip(
                    "ffmpeg", cfg, out_p, duration_sec=1.5, width=640, height=360, fps=24, preview_png=prev_p
                )
                self.assertTrue(out_p.is_file())
                self.assertGreater(out_p.stat().st_size, 3000)
                self.assertTrue(prev_p.is_file())

    def test_preflight_hook_velocity_and_opening_motion_warnings(self) -> None:
        slow_hook_ep = {
            "episode_id": "test_slow_hook",
            "title": "Every Probe Sent Into Venus's 855°F Sky",
            "thumbnail_text": "127 MINUTES",
            "channel": "Uncharted Time",
            "format": "documentary",
            "altered_synthetic_disclosure": True,
            "resolution": [1920, 1080],
            "style_prefix": "cinematic 70mm space documentary photography",
            "segments": [
                {
                    "id": "seg_01_hook",
                    "narration": (
                        "You have 32 minutes on Venus before 855-degree heat crushes your hull, "
                        "yet this 1982 probe refused to die. Why?"
                    ),
                    "visuals": [
                        {
                            "id": "shot_01_static",
                            "mode": "kenburns",
                            "weight": 0.50,
                            "generate_keyframe_prompt": "Bright golden sulfur sky over dry basalt slabs.",
                        },
                        {
                            "id": "shot_02_static",
                            "mode": "kenburns",
                            "weight": 0.50,
                            "generate_keyframe_prompt": "Wide rocky plain under amber sky.",
                        },
                    ],
                }
            ],
        }
        fake_manifest = {"segments": {"seg_01_hook": {"duration_sec": 22.0, "audio_path": ""}}}
        rep = preflight_qa.audit_episode(slow_hook_ep, audio_manifest=fake_manifest)
        warn_codes = {w["code"] for w in rep["warnings"]}
        self.assertIn("HOOK_OPENING_NOT_MOTION", warn_codes)
        self.assertIn("HOOK_VISUAL_VELOCITY_LOW", warn_codes)

    def test_ab_thumbnails_and_mobile_160x90_legibility_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            hero = td_path / "hero.png"
            # Bright high-contrast warm amber scene
            im = Image.new("RGB", (1280, 720), (218, 165, 70))
            for y in range(420, 720):
                for x in range(1280):
                    im.putpixel((x, y), (45, 38, 30))
            im.save(hero)

            paths, audits = qa_video.export_ab_thumbnails(
                hero, td_path / "thumbs",
                thumbnail_text="127 MINUTES",
                compare_pair=("32 MIN LIMIT", "127 MIN ALIVE"),
            )
            self.assertEqual(len(paths), 3)
            self.assertEqual(len(audits), 3)
            for p, au in zip(paths, audits):
                self.assertTrue(p.is_file())
                self.assertEqual(au["mobile_size"], "160x90")
                self.assertTrue(au["passed"], msg=au)

    def test_shorts_related_cta_overlay_and_outlier_duration_parser(self) -> None:
        self.assertEqual(collect_niche_outliers.parse_iso8601_duration("PT9M14S"), 554)
        self.assertEqual(collect_niche_outliers.parse_iso8601_duration("PT1H2M3S"), 3723)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "short_end.mp4"
            out = td_path / "short_cta.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi",
                    "-i", "color=c=0x1c2430:s=1080x1920:d=3.0:r=24",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            res = assemble_video.maybe_overlay_related_cta(
                "ffmpeg", src, out,
                {"related_video_cta_label": "FULL 8-MIN DOCUMENTARY BELOW"},
                1080, 1920, 24, td_path,
            )
            self.assertEqual(res, out)
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
