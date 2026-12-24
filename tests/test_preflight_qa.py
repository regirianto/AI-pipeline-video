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


if __name__ == "__main__":
    unittest.main()
