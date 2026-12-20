import json
import shutil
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
import qa_video
import subtitle_aligner


class TestPipelineV3Upgrades(unittest.TestCase):
    def test_smooth_kenburns_motions(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            img = tdir / "still.png"
            Image.new("RGB", (640, 360), (45, 70, 110)).save(img)
            for motion in ("drift_up", "pan_right_zoom_in"):
                out_mp4 = tdir / f"kb_{motion}.mp4"
                assemble_video.render_kenburns(ffmpeg, img, out_mp4, 1.5, 320, 180, 24, motion=motion)
                self.assertTrue(out_mp4.exists() and out_mp4.stat().st_size > 1000)
                dur = assemble_video.probe_duration(out_mp4)
                self.assertAlmostEqual(dur, 1.5, delta=0.15)

    def test_multi_bgm_chapter_crossfade(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bgm1, bgm2 = tdir / "bgm1.wav", tdir / "bgm2.wav"
            for freq, dest in ((220, bgm1), (330, bgm2)):
                subprocess.run(
                    [
                        ffmpeg, "-y", "-v", "error",
                        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration=6.0",
                        "-ac", "2", "-c:a", "pcm_s16le", str(dest),
                    ],
                    check=True,
                )
            out_bed = tdir / "chapters.wav"
            res = assemble_video.build_chapter_bgm_bed(
                ffmpeg,
                unit_starts=[0.0, 4.0, 8.0],
                unit_durations=[4.0, 4.0, 4.0],
                unit_bgm_paths=[bgm1, bgm1, bgm2],
                out_wav=out_bed,
                crossfade_sec=1.5,
            )
            self.assertEqual(res, out_bed)
            self.assertTrue(out_bed.exists())
            self.assertAlmostEqual(assemble_video.probe_duration(out_bed), 12.0, delta=0.25)

    def test_color_grade_presets_ffmpeg(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not on PATH")
        self.assertIn("calm_space", assemble_video.COLOR_GRADE_PRESETS)
        self.assertIn("venus_amber", assemble_video.COLOR_GRADE_PRESETS)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src, dst = tdir / "src.mp4", tdir / "graded.mp4"
            subprocess.run(
                [
                    ffmpeg, "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=navy:s=320x180:r=24:d=1.5",
                    "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=1.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "48000", "-ac", "2", str(src),
                ],
                check=True,
            )
            summary = assemble_video.apply_mastering_and_beds(
                ffmpeg, src, dst,
                ambient_path=None, ambient_vol=0.0,
                bgm_path=None, bgm_vol=0.0,
                ducking=False, loudnorm=True,
                color_grade="calm_space",
            )
            self.assertIn("grade=calm_space", summary)
            self.assertTrue(dst.exists() and dst.stat().st_size > 1000)

    def test_subtitle_aligner_preserves_display_text_and_monotonic_bounds(self) -> None:
        chunks = ["Outside: 855 degrees,", "hot enough to melt", "lead.", "a 4,500\u2011year\u2011old diary."]
        # Whisper hears "led" instead of "lead" and "forty five hundred" instead of "4,500-year-old"
        whisper_words = [
            ("Outside", 0.10, 0.55),
            ("855", 0.60, 1.30),
            ("degrees", 1.35, 1.85),
            ("hot", 2.00, 2.25),
            ("enough", 2.26, 2.55),
            ("to", 2.56, 2.70),
            ("melt", 2.72, 3.05),
            ("led", 3.08, 3.45),
            ("a", 4.10, 4.20),
            ("forty", 4.22, 4.55),
            ("five", 4.56, 4.80),
            ("hundred", 4.82, 5.15),
            ("year", 5.16, 5.40),
            ("old", 5.42, 5.65),
            ("diary", 5.68, 6.20),
        ]
        cues = subtitle_aligner.map_words_to_chunks(chunks, whisper_words, seg_start=10.0, seg_end_cap=16.8)
        self.assertIsNotNone(cues)
        assert cues is not None
        self.assertEqual(len(cues), 4)
        self.assertEqual([c[2] for c in cues], chunks)
        prev_end = 10.0
        for st, en, _txt in cues:
            self.assertGreaterEqual(st, prev_end)
            self.assertGreater(en, st)
            self.assertLessEqual(en, 16.8)
            prev_end = en

    def test_qa_video_contact_sheet_thumbnails_and_srt_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            items = []
            for idx, col in enumerate(((30, 50, 90), (180, 110, 40), (20, 90, 80), (90, 40, 60)), 1):
                p = tdir / f"shot_{idx:02d}.png"
                im = Image.new("RGB", (720, 1280), col)
                im.save(p)
                items.append((f"shot_{idx:02d}", "cinema", p))
            sheet = qa_video.build_contact_sheet(items, tdir / "sheet.png", cols=2)
            self.assertIsNotNone(sheet)
            self.assertTrue(sheet is not None and sheet.exists())

            thumbs = qa_video.export_thumbnails(items, tdir / "thumbs", count=3)
            self.assertEqual(len(thumbs), 3)
            with Image.open(thumbs[0]) as th:
                self.assertEqual(th.size, (1280, 720))

            srt_p = tdir / "clean.srt"
            srt_p.write_text(
                "1\n00:00:00,100 --> 00:00:01,500\nClean cue one.\n\n"
                "2\n00:00:01,600 --> 00:00:03,000\nClean cue two.\n",
                encoding="utf-8",
            )
            audit = qa_video.audit_srt(srt_p)
            self.assertTrue(audit["clean"])
            self.assertEqual(audit["cue_count"], 2)

    def test_escape_drawtext_handles_apostrophe_safely(self) -> None:
        escaped = assemble_video.escape_drawtext("YOU'RE UNTETHERED: 100%")
        self.assertNotIn("'", escaped)
        self.assertIn("\u2019", escaped)
        self.assertIn("\\:", escaped)
        self.assertIn("\\%", escaped)


if __name__ == "__main__":
    unittest.main()
