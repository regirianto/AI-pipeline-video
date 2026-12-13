import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from assemble_video import (
    chunk_subtitle_text,
    compute_crossfade_timeline,
    compute_mute_and_silence_windows,
    concat_av_units_with_crossfade,
    prevent_orphan_hyphens,
    sanitize_overlay_title,
    sanitize_subtitle_text,
    write_chunked_srt,
)


class TestSubtitleSanitizer(unittest.TestCase):
    def test_removes_em_and_en_dashes_in_subtitles(self) -> None:
        self.assertEqual(
            sanitize_subtitle_text("But the exact ramp system—and every construction detail—remains debated."),
            "But the exact ramp system, and every construction detail, remains debated.",
        )
        self.assertEqual(
            sanitize_subtitle_text("Stone blocks – hauled by hand - built the tomb."),
            "Stone blocks, hauled by hand, built the tomb.",
        )

    def test_preserves_standard_compound_hyphens_opsi_1(self) -> None:
        self.assertEqual(
            sanitize_subtitle_text("And one clue comes from a 4,500-year-old diary."),
            "And one clue comes from a 4,500-year-old diary.",
        )

    def test_overlay_title_replaces_em_dash_with_colon(self) -> None:
        self.assertEqual(
            sanitize_overlay_title("RAMP THEORY — EXACT DESIGN UNKNOWN"),
            "RAMP THEORY: EXACT DESIGN UNKNOWN",
        )
        self.assertEqual(
            sanitize_overlay_title("MERER'S 4,500-YEAR-OLD LOGBOOK"),
            "MERER'S 4,500-YEAR-OLD LOGBOOK",
        )

    def test_chunking_avoids_dangling_tail_words(self) -> None:
        self.assertEqual(
            chunk_subtitle_text("Did ancient Egyptians really build the pyramids? The evidence says yes.", max_words=6),
            [
                "Did ancient Egyptians really build",
                "the pyramids?",
                "The evidence says yes.",
            ],
        )
        self.assertEqual(
            chunk_subtitle_text("And one clue comes from a 4,500-year-old diary.", max_words=6),
            [
                "And one clue comes",
                "from a 4,500-year-old diary.",
            ],
        )
        self.assertEqual(
            chunk_subtitle_text("It records his crew moving fine limestone by boat from Tura to Giza.", max_words=6),
            [
                "It records his crew moving fine",
                "limestone by boat from Tura",
                "to Giza.",
            ],
        )

    def test_chunking_em_dash_clause_breaks_cleanly(self) -> None:
        chunks = chunk_subtitle_text(
            "But the exact ramp system—and every construction detail—remains debated.",
            max_words=6,
        )
        self.assertTrue(all("—" not in c and "–" not in c for c in chunks))
        self.assertEqual(
            chunks,
            [
                "But the exact ramp system,",
                "and every construction detail, remains debated.",
            ],
        )

    def test_venera_pause_strip_and_non_breaking_hyphen(self) -> None:
        self.assertEqual(
            sanitize_subtitle_text("Then, its lens cap popped off—and it recorded audio. [1.8s pause for Venus audio showcase]"),
            "Then, its lens cap popped off, and it recorded audio.",
        )
        self.assertEqual(
            sanitize_subtitle_text("—because Venus's air is so thick, the lander sank."),
            "because Venus's air is so thick, the lander sank.",
        )
        self.assertEqual(
            sanitize_subtitle_text("passing minute 32... [0.3s pause] minute 60... [0.3s pause] minute 100."),
            "passing minute 32, minute 60, minute 100.",
        )
        self.assertEqual(prevent_orphan_hyphens("a 4,500-year-old air-brake"), "a 4,500\u2011year\u2011old air\u2011brake")

    def test_segment_crossfade_timeline_and_zero_drift_srt(self) -> None:
        eff, starts, total = compute_crossfade_timeline([5.0, 6.0, 4.0], 1.0)
        self.assertEqual(eff, 1.0)
        self.assertEqual(starts, [0.0, 4.0, 9.0])
        self.assertEqual(total, 13.0)

        # Short clip safety clamp (35% of min duration)
        eff_s, starts_s, total_s = compute_crossfade_timeline([5.0, 1.0], 1.0)
        self.assertEqual(eff_s, 0.35)
        self.assertEqual(starts_s, [0.0, 4.65])
        self.assertEqual(total_s, 5.65)

        with tempfile.TemporaryDirectory() as tmp:
            srt_p = Path(tmp) / "test.srt"
            n = write_chunked_srt(
                [("First segment.", 5.0), ("Second segment.", 6.0), ("Third segment.", 4.0)],
                srt_p,
                max_words=6,
                unit_starts=starts,
            )
            self.assertEqual(n, 3)
            srt_txt = srt_p.read_text(encoding="utf-8")
            self.assertIn("00:00:04,120 -->", srt_txt)
            self.assertIn("00:00:09,120 -->", srt_txt)

    def test_ffmpeg_segment_crossfade_smoke(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            u1, u2, out = tdir / "u1.mp4", tdir / "u2.mp4", tdir / "merged.mp4"
            for color, freq, dest in (("navy", 220, u1), ("maroon", 330, u2)):
                subprocess.run(
                    [
                        ffmpeg, "-y", "-v", "error",
                        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=24:d=2.0",
                        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration=2.0",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-ar", "48000", "-ac", "2",
                        str(dest),
                    ],
                    check=True,
                )
            starts, total_dur, eff = concat_av_units_with_crossfade(
                ffmpeg, [u1, u2], [2.0, 2.0], out, tdir, fps=24, crossfade_sec=0.5,
            )
            self.assertEqual(eff, 0.5)
            self.assertEqual(starts, [0.0, 1.5])
            self.assertAlmostEqual(total_dur, 3.5, delta=0.15)
            self.assertTrue(out.exists() and out.stat().st_size > 1000)

    def test_tail_silence_never_clips_speech_or_next_segment_under_crossfade(self) -> None:
        # Reproduce seg_08 (speech=8.955s, pad=0.25 + tail_silence=1.25 -> 10.455s)
        # followed by seg_09 (7.78s) with segment_crossfade_sec=0.45
        eff, starts, _total = compute_crossfade_timeline([10.455, 7.78], 0.45)
        self.assertEqual(eff, 0.45)
        self.assertAlmostEqual(starts[1], 10.005, places=3)

        flags = [
            {"ambient_mute": False, "bgm_mute": False, "tail_silence_sec": 1.25, "speech_dur": 8.955},
            {"ambient_mute": False, "bgm_mute": False, "tail_silence_sec": 0.0, "speech_dur": 7.18},
        ]
        _amb, _bgm, sil = compute_mute_and_silence_windows(starts, [10.455, 7.78], flags)
        self.assertEqual(len(sil), 1)
        sil_start, sil_end = sil[0]
        # Must protect full vocal tail of "died." (>= speech_dur + 0.15s)
        self.assertGreaterEqual(sil_start, 8.955 + 0.15)
        # Must end strictly before seg_09 ("Over") starts
        self.assertLessEqual(sil_end, starts[1] - 0.05)
        # Still leaves a crisp dramatic dead-silence beat (>= 0.70s)
        self.assertGreaterEqual(sil_end - sil_start, 0.70)

        with tempfile.TemporaryDirectory() as tmp:
            srt_p = Path(tmp) / "seg89.srt"
            write_chunked_srt(
                [("The signal died.", 10.455), ("Over forty years later.", 7.78)],
                srt_p,
                max_words=4,
                unit_starts=starts,
                unit_speech_durs=[8.955, 7.18],
            )
            srt_txt = srt_p.read_text(encoding="utf-8")
            # Parse timestamps to verify cue 1 ends strictly before cue 2 begins
            times = [ln for ln in srt_txt.splitlines() if " --> " in ln]
            self.assertEqual(len(times), 2)
            c1_end = times[0].split(" --> ")[1]
            c2_start = times[1].split(" --> ")[0]
            self.assertLess(c1_end, c2_start)


if __name__ == "__main__":
    unittest.main()
