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


class TestPipelineV5QuickUpgrades(unittest.TestCase):
    def test_parse_output_resolution_landscape_and_portrait(self) -> None:
        self.assertEqual(assemble_video.parse_output_resolution("", 1280, 720), (1280, 720))
        self.assertEqual(assemble_video.parse_output_resolution("1080p", 1280, 720), (1920, 1080))
        self.assertEqual(assemble_video.parse_output_resolution("1440p", 1280, 720), (2560, 1440))
        self.assertEqual(assemble_video.parse_output_resolution("1080p", 720, 1280), (1080, 1920))
        self.assertEqual(assemble_video.parse_output_resolution("1440p", 720, 1280), (1440, 2560))
        self.assertEqual(assemble_video.parse_output_resolution("1920x1080", 1280, 720), (1920, 1080))
        self.assertEqual(assemble_video.parse_output_resolution([2560, 1440], 1280, 720), (2560, 1440))

    def test_voice_polish_filter_and_ffmpeg_smoke(self) -> None:
        self.assertEqual(assemble_video.build_voice_polish_filter("none"), "")
        self.assertEqual(assemble_video.build_voice_polish_filter(False), "")
        flt = assemble_video.build_voice_polish_filter("documentary")
        self.assertIn("highpass=f=75", flt)
        self.assertIn("equalizer=f=3200", flt)
        self.assertIn("acompressor=", flt)
        self.assertEqual(assemble_video.build_voice_polish_filter(True), flt)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            vid = td_path / "v.mp4"
            aud = td_path / "vo.wav"
            out = td_path / "muxed.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=0x112233:s=1920x1080:d=2.0:r=24",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=220:duration=1.6",
                    "-ar", "48000", "-ac", "1", str(aud),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            dur = assemble_video.sync_video_with_audio(
                ffmpeg="ffmpeg",
                video_mp4=vid,
                audio_path=aud,
                out_mp4=out,
                fps=24,
                pad_sec=0.3,
                voice_polish="documentary",
            )
            self.assertTrue(out.exists())
            self.assertGreaterEqual(dur, 1.8)

    def test_1080p_mastering_with_film_grain_and_scaled_callout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            card_720 = assemble_video.render_callout_card_png(
                {"kicker": "VENUS", "value": "855°F · 127 MIN"},
                td_path / "c720.png", 1280, 720,
            )
            card_1080 = assemble_video.render_callout_card_png(
                {"kicker": "VENUS", "value": "855°F · 127 MIN"},
                td_path / "c1080.png", 1920, 1080,
            )
            with Image.open(card_720) as im720, Image.open(card_1080) as im1080:
                self.assertGreater(im1080.size[0], im720.size[0])
                self.assertGreater(im1080.size[1], im720.size[1])

            src = td_path / "src_1080.mp4"
            out = td_path / "final_1080.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "color=c=0x101824:s=1920x1080:d=2.0:r=24",
                    "-f", "lavfi", "-i", "sine=frequency=180:duration=2.0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "48000", "-ac", "2",
                    str(src),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            summary = assemble_video.apply_mastering_and_beds(
                ffmpeg="ffmpeg",
                merged_mp4=src,
                out_path=out,
                ambient_path=None,
                ambient_vol=0.1,
                bgm_path=None,
                bgm_vol=0.1,
                ducking=False,
                loudnorm=True,
                color_grade="none",
                film_grain=3,
            )
            self.assertIn("grain=3", summary)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 5000)

            # Verify no duplicate noise when preset already embeds film grain
            out_dedup = td_path / "final_dedup.mp4"
            summary_dedup = assemble_video.apply_mastering_and_beds(
                ffmpeg="ffmpeg",
                merged_mp4=src,
                out_path=out_dedup,
                ambient_path=None,
                ambient_vol=0.1,
                bgm_path=None,
                bgm_vol=0.1,
                ducking=False,
                loudnorm=True,
                color_grade="calm_space",
                film_grain=3,
            )
            self.assertIn("grade=calm_space", summary_dedup)
            self.assertNotIn("grain=3", summary_dedup)


if __name__ == "__main__":
    unittest.main()
