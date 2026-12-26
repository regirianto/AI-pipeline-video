"""Unit tests for the $0 Pre-Flight Production QA Gate (preflight_qa.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import preflight_qa  # noqa: E402


class TestPreflightQA(unittest.TestCase):
    def test_catches_all_critical_preflight_bugs(self):
        bad_ep = {
            "episode_id": "test_bad",
            "format": "documentary",
            "resolution": [1920, 1080],
            "segment_crossfade_sec": 1.0,
            "audio_pad_sec": 0.4,
            "style_prefix": "cinematic IMAX space photography",
            "segments": [
                {
                    "id": "seg_01",
                    "tail_silence_sec": 0.9,
                    "narration": "A 1982 probe on Venus met Huygens on Titan.",
                    "visuals": [
                        {
                            "id": "shot_01",
                            "mode": "i2v_14b",
                            "weight": 0.30,
                            "generate_keyframe_prompt": "Venera lander with zero fire and no lava.",
                        },
                        {
                            "id": "shot_02",
                            "mode": "kenburns",
                            "weight": 0.70,
                            "generate_keyframe_prompt": "Wide shot of Venera lander.",
                        },
                        {
                            "id": "shot_03",
                            "mode": "kenburns",
                            "weight": 0.0,
                            "generate_keyframe_prompt": "Another Venera lander angle.",
                        },
                    ],
                }
            ],
        }
        fake_manifest = {
            "segments": {
                "seg_01": {"duration_sec": 30.0, "audio_path": ""}
            }
        }
        report = preflight_qa.audit_episode(bad_ep, audio_manifest=fake_manifest)
        self.assertFalse(report["passed"])
        err_codes = {e["code"] for e in report["errors"]}
        warn_codes = {w["code"] for w in report["warnings"]}
        self.assertIn("IMAX_WATERMARK_TRIGGER", err_codes)
        self.assertIn("SILENCE_SWALLOWED_BY_CROSSFADE", err_codes)
        self.assertIn("I2V_CLAMP_OVERFLOW", err_codes)
        self.assertIn("KENBURNS_TOO_LONG", err_codes)
        self.assertIn("NEGATION_IN_POSITIVE_PROMPT", err_codes)
        self.assertIn("HERO_WITHOUT_SUBJECT_REF", warn_codes)
        self.assertEqual(len(report["mandatory_wav_listen_check"]), 1)

    def test_clean_episode_passes_preflight(self):
        good_ep = {
            "episode_id": "test_good",
            "format": "documentary_short",
            "resolution": [1080, 1920],
            "segment_crossfade_sec": 0.35,
            "audio_pad_sec": 0.2,
            "style_prefix": "cinematic 70mm space documentary photography",
            "segments": [
                {
                    "id": "seg_01",
                    "tail_silence_sec": 1.0,
                    "narration": "In 1982, Huygens and Philae inspired engineers.",
                    "visuals": [
                        {
                            "id": "shot_01",
                            "mode": "i2v_14b",
                            "weight": 0.40,
                            "generate_keyframe_prompt": "Bright golden sulfur sky over dry basalt slabs.",
                        },
                        {
                            "id": "shot_02",
                            "mode": "kenburns",
                            "weight": 0.60,
                            "generate_keyframe_prompt": "Close rocky plain under diffused amber haze.",
                        },
                    ],
                }
            ],
        }
        fake_manifest = {"segments": {"seg_01": {"duration_sec": 10.0, "audio_path": ""}}}
        report = preflight_qa.audit_episode(good_ep, audio_manifest=fake_manifest)
        self.assertTrue(report["passed"], msg=report["errors"])
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["warning_count"], 0)

    def test_youtube_packaging_and_synthetic_disclosure_gates(self):
        weak_yt_ep = {
            "episode_id": "test_yt_weak",
            "title": "Amazing Incredible Space Probe Story Without Any Numbers At All Ever",
            "channel": "Uncharted Time",
            "format": "documentary",
            "altered_synthetic_disclosure": False,
            "resolution": [1920, 1080],
            "style_prefix": "cinematic 70mm space documentary photography",
            "segments": [
                {
                    "id": "seg_01_hook",
                    "narration": "In 1982, a Soviet spacecraft landed on the surface of Venus and took photos.",
                    "visuals": [
                        {
                            "id": "shot_01",
                            "mode": "kenburns",
                            "weight": 1.0,
                            "generate_keyframe_prompt": "Bright golden sulfur sky over dry basalt slabs.",
                        }
                    ],
                }
            ],
        }
        fake_manifest = {"segments": {"seg_01_hook": {"duration_sec": 10.0, "audio_path": ""}}}
        report = preflight_qa.audit_episode(weak_yt_ep, audio_manifest=fake_manifest)
        self.assertFalse(report["passed"])
        err_codes = {e["code"] for e in report["errors"]}
        warn_codes = {w["code"] for w in report["warnings"]}
        self.assertIn("MISSING_SYNTHETIC_DISCLOSURE", err_codes)
        self.assertIn("TITLE_PACKAGING_SUBOPTIMAL", warn_codes)
        self.assertIn("WEAK_OPENING_HOOK", warn_codes)
        self.assertIsNotNone(report["title_qa"])
        self.assertIsNotNone(report["hook_qa"])
        self.assertLess(report["hook_qa"]["verdict"], 73)

        strong_yt_ep = {
            "episode_id": "test_yt_strong",
            "title": "Every Probe Sent Into Venus's 855°F Sky",
            "thumbnail_text": "127 MIN LIMIT",
            "channel": "Uncharted Time",
            "format": "documentary",
            "altered_synthetic_disclosure": True,
            "resolution": [1920, 1080],
            "style_prefix": "cinematic 70mm space documentary photography",
            "segments": [
                {
                    "id": "seg_01_hook",
                    "narration": (
                        "You have 32 minutes on Venus before 855-degree acid crushes your hull, "
                        "yet this 1982 probe refused to die. Why? Over two decades engineers tried again."
                    ),
                    "visuals": [
                        {
                            "id": "shot_01",
                            "mode": "kenburns",
                            "weight": 1.0,
                            "generate_keyframe_prompt": "Bright golden sulfur sky over dry basalt slabs.",
                        }
                    ],
                }
            ],
        }
        strong_manifest = {"segments": {"seg_01_hook": {"duration_sec": 500.0, "audio_path": ""}}}
        # Adjust weights so kenburns isn't > 14.5s
        strong_yt_ep["segments"][0]["visuals"] = [
            {
                "id": f"shot_{i:02d}",
                "mode": "kenburns",
                "weight": 1.0 / 40.0,
                "generate_keyframe_prompt": "Bright golden sulfur sky over dry basalt slabs.",
            }
            for i in range(40)
        ]
        rep_strong = preflight_qa.audit_episode(strong_yt_ep, audio_manifest=strong_manifest)
        self.assertTrue(rep_strong["passed"], msg=rep_strong["errors"])
        self.assertEqual(rep_strong["title_qa"]["score"], 100)
        self.assertGreaterEqual(rep_strong["hook_qa"]["verdict"], 73)
        self.assertNotIn("WEAK_OPENING_HOOK", {w["code"] for w in rep_strong["warnings"]})
        self.assertNotIn("TITLE_PACKAGING_SUBOPTIMAL", {w["code"] for w in rep_strong["warnings"]})

    def test_ai_disclosure_badge_render_and_overlay(self):
        import subprocess
        import tempfile
        from PIL import Image
        import assemble_video

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            badge_16x9 = assemble_video.render_ai_disclosure_badge_png(
                "AI RECONSTRUCTION", td_path / "badge_1080p.png", 1920, 1080
            )
            badge_9x16 = assemble_video.render_ai_disclosure_badge_png(
                "AI RECONSTRUCTION", td_path / "badge_shorts.png", 1080, 1920
            )
            self.assertIsNotNone(badge_16x9)
            self.assertIsNotNone(badge_9x16)
            with Image.open(badge_16x9) as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertGreater(im.size[0], 100)
                self.assertLess(im.size[0], 500)

            src_mp4 = td_path / "src.mp4"
            out_mp4 = td_path / "out_disclosed.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi",
                    "-i", "color=c=0xc8963e:s=1920x1080:d=3.5:r=24",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src_mp4),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            res = assemble_video.maybe_overlay_ai_disclosure(
                "ffmpeg", src_mp4, out_mp4,
                {"altered_synthetic_disclosure": True},
                1920, 1080, 24, td_path,
            )
            self.assertEqual(res, out_mp4)
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 2000)


if __name__ == "__main__":
    unittest.main()
