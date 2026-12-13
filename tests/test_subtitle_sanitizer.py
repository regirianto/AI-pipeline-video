import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from assemble_video import chunk_subtitle_text, sanitize_overlay_title, sanitize_subtitle_text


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


if __name__ == "__main__":
    unittest.main()
