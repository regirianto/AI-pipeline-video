import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import assemble_video
import preflight_qa
import qa_video
import vast_manager


class TestPipelineV4Upgrades(unittest.TestCase):
    def test_callout_card_render_and_ffmpeg_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 16:9 card PNG
            png_16x9 = td_path / "card_16x9.png"
            out_png = assemble_video.render_callout_card_png(
                callout={
                    "kicker": "VENUS · MARCH 1, 1982",
                    "value": "855°F · 89 ATM · 127 MIN",
                    "subtitle": "Survived 4x its 32-minute design limit",
                    "position": "top_left",
                },
                out_png=png_16x9,
                video_w=1280,
                video_h=720,
            )
            self.assertEqual(out_png, png_16x9)
            self.assertTrue(png_16x9.exists())
            with Image.open(png_16x9) as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertGreater(im.size[0], 100)
                self.assertLessEqual(im.size[0], int(1280 * 0.85))
                self.assertGreater(im.size[1], 40)
                self.assertIsNotNone(im.getchannel("A").getbbox())

            # 9:16 card PNG
            png_9x16 = td_path / "card_9x16.png"
            assemble_video.render_callout_card_png(
                callout={
                    "kicker": "MARS · OPPORTUNITY",
                    "value": "5,111 SOLS · 28.06 MI",
                },
                out_png=png_9x16,
                video_w=720,
                video_h=1280,
            )
            with Image.open(png_9x16) as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertLessEqual(im.size[0], int(720 * 0.85))
                self.assertIsNotNone(im.getchannel("A").getbbox())

            # Smoke test live FFmpeg overlay on a 2s synthetic clip
            base_mp4 = td_path / "base.mp4"
            out_mp4 = td_path / "overlaid.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=0x443322:s=1280x720:d=2.0:r=24",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(base_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            overlaid = assemble_video.maybe_overlay_callout_card(
                ffmpeg="ffmpeg",
                in_mp4=base_mp4,
                out_mp4=out_mp4,
                callout={
                    "kicker": "TITAN · JAN 14, 2005",
                    "value": "-290°F · 72 MIN ON SURFACE",
                    "start": 0.2,
                    "duration": 1.4,
                    "position": "bottom_left",
                },
                width=1280,
                height=720,
                fps=24,
                tmp_dir=td_path,
            )
            self.assertEqual(overlaid, out_mp4)
            self.assertTrue(overlaid.exists())
            self.assertGreater(overlaid.stat().st_size, 1000)

    def test_multi_bgm_mood_library_exists_and_valid(self) -> None:
        expected = ["bgm_tension.mp3", "bgm_wonder.mp3", "bgm_melancholy.mp3"]
        for fname in expected:
            p = ROOT / "assets" / fname
            self.assertTrue(p.exists(), f"Missing generated BGM mood file: {p}")
            self.assertGreater(p.stat().st_size, 500_000, f"BGM file unexpectedly small: {p}")
            dur = assemble_video.probe_duration(p)
            self.assertGreaterEqual(dur, 60.0, f"BGM loop too short ({dur}s): {p}")

    def test_bright_opening_frame_luma_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dark_img = td_path / "dark_space.png"
            bright_img = td_path / "bright_venus.png"
            Image.new("RGB", (640, 360), (14, 16, 22)).save(dark_img)
            Image.new("RGB", (640, 360), (190, 145, 78)).save(bright_img)

            dark_short = qa_video.measure_image_luma(dark_img, is_portrait=True)
            self.assertFalse(dark_short["passed"])
            self.assertLess(dark_short["mean_luma"], 30.0)
            self.assertGreater(dark_short["dark_pct"], 90.0)

            bright_short = qa_video.measure_image_luma(bright_img, is_portrait=True)
            self.assertTrue(bright_short["passed"])
            self.assertGreater(bright_short["mean_luma"], 120.0)
            self.assertLess(bright_short["dark_pct"], 5.0)

            # Verify preflight_qa emits DARK_OPENING_FRAME warning when opening keyframe is dark
            ep_dir = td_path / "outputs" / "ep_dark_test"
            ep_dir.mkdir(parents=True)
            (ep_dir / "shot_01_keyframe.png").write_bytes(dark_img.read_bytes())
            episode_dict = {
                "episode_id": "ep_dark_test",
                "title": "Dark Opening Test",
                "aspect_ratio": "9:16",
                "segments": [
                    {
                        "id": "seg_01",
                        "narration": "A short test narration about Venus.",
                        "visuals": [
                            {
                                "id": "shot_01",
                                "mode": "kenburns",
                                "keyframe_prompt": "Wide shot of Venus lander on amber plains.",
                                "weight": 1.0,
                            }
                        ],
                    }
                ],
            }
            orig_root = preflight_qa.ROOT_DIR
            try:
                preflight_qa.ROOT_DIR = td_path
                report = preflight_qa.audit_episode(episode_dict)
            finally:
                preflight_qa.ROOT_DIR = orig_root
            codes = [w["code"] for w in report["warnings"]]
            self.assertIn("DARK_OPENING_FRAME", codes)

    def test_vast_manager_env_flags_and_hf_token_redaction(self) -> None:
        disp = vast_manager.build_container_env_flags(
            hard_timeout_min=90,
            req_modes=["keyframe_zimage", "i2v_14b"],
            api_key="secret_vast_123",
            hf_token="hf_secret_abc",
            redact=True,
        )
        self.assertIn("-e HARD_TIMEOUT_MIN=90", disp)
        self.assertIn("-e REQUIRED_MODES=keyframe_zimage,i2v_14b", disp)
        self.assertIn("-e VAST_API_KEY=<REDACTED>", disp)
        self.assertIn("-e HF_TOKEN=<REDACTED>", disp)
        self.assertNotIn("secret_vast_123", disp)
        self.assertNotIn("hf_secret_abc", disp)

        runtime = vast_manager.build_container_env_flags(
            hard_timeout_min=90,
            req_modes=["i2v_14b"],
            api_key="secret_vast_123",
            hf_token="hf_secret_abc",
            redact=False,
        )
        self.assertIn("-e VAST_API_KEY=secret_vast_123", runtime)
        self.assertIn("-e HF_TOKEN=hf_secret_abc", runtime)

    def test_vast_manager_cli_keep_alive_and_reuse_dry_run(self) -> None:
        env = os.environ.copy()
        env["HF_TOKEN"] = "hf_dummy_test_token_do_not_print"
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "vast_manager.py"),
                "--episode",
                str(ROOT / "episodes" / "doc04_probes_on_alien_worlds.json"),
                "--stage",
                "keyframes",
                "--keep-alive",
                "--reuse-instance",
                "999999",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        out = proc.stdout
        self.assertIn("Reuse Instance  : ID=999999", out)
        self.assertIn("--keep-alive ACTIVE", out)
        self.assertIn("HF Auth         : ENABLED", out)
        self.assertNotIn("hf_dummy_test_token_do_not_print", out)


if __name__ == "__main__":
    unittest.main()
