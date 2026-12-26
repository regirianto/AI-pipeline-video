import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tts_text_normalizer import normalize_tts_text


class TestTtsTextNormalizer(unittest.TestCase):
    def test_short02_4500_year_old_option_b(self) -> None:
        self.assertEqual(
            normalize_tts_text("And one clue comes from a 4,500-year-old diary."),
            "And one clue comes from a forty-five hundred year old diary.",
        )

    def test_era_years(self) -> None:
        self.assertEqual(
            normalize_tts_text("Built circa 2600 BCE during Khufu's reign."),
            "Built circa twenty-six hundred B C E during Khufu's reign.",
        )
        self.assertEqual(
            normalize_tts_text("Rome fell in 476 AD, long after 44 BC."),
            "Rome fell in four seventy-six A D, long after forty-four B C.",
        )
        self.assertEqual(
            normalize_tts_text("Around 3,000 BCE in Egypt."),
            "Around three thousand B C E in Egypt.",
        )

    def test_calendar_years(self) -> None:
        self.assertEqual(
            normalize_tts_text("In 1994, archaeologists found it."),
            "In nineteen ninety-four, archaeologists found it.",
        )
        self.assertEqual(
            normalize_tts_text("In 1905, the excavation began."),
            "In nineteen oh-five, the excavation began.",
        )
        self.assertEqual(
            normalize_tts_text("In 1900, photography was rare."),
            "In nineteen hundred, photography was rare.",
        )
        self.assertEqual(
            normalize_tts_text("In 2000, a new century started."),
            "In two thousand, a new century started.",
        )
        self.assertEqual(
            normalize_tts_text("In 2008, the site expanded."),
            "In two thousand eight, the site expanded.",
        )
        self.assertEqual(
            normalize_tts_text("In 2024, researchers confirmed it."),
            "In twenty twenty-four, researchers confirmed it.",
        )

    def test_year_ranges_and_decades(self) -> None:
        self.assertEqual(
            normalize_tts_text("Between 1914 and 1918, Europe changed."),
            "Between nineteen fourteen and nineteen eighteen, Europe changed.",
        )
        self.assertEqual(
            normalize_tts_text("The 1914–1918 conflict reshaped borders."),
            "The nineteen fourteen to nineteen eighteen conflict reshaped borders.",
        )
        self.assertEqual(
            normalize_tts_text("In the 1980s and 1900s, and later the 2000s."),
            "In the nineteen eighties and nineteen hundreds, and later the two thousands.",
        )

    def test_quantities_and_compounds(self) -> None:
        self.assertEqual(
            normalize_tts_text("4,000 workers hauled 4,520 blocks."),
            "four thousand workers hauled four thousand five hundred twenty blocks.",
        )
        self.assertEqual(
            normalize_tts_text("A 66-million-year-old crater and a 2.5-ton block."),
            "A sixty-six million year old crater and a two point five ton block.",
        )
        self.assertEqual(
            normalize_tts_text("A team of 1500 workers moved 4,500 stones."),
            "A team of fifteen hundred workers moved forty-five hundred stones.",
        )

    def test_em_dash_spacing(self) -> None:
        self.assertEqual(
            normalize_tts_text("But the exact ramp system—and every construction detail—remains debated."),
            "But the exact ramp system — and every construction detail — remains debated.",
        )

    def test_calendar_dates_voyager(self) -> None:
        self.assertEqual(
            normalize_tts_text("On November 14, 2026, Voyager 1 stopped sending data."),
            "On November fourteenth, twenty twenty-six, Voyager 1 stopped sending data.",
        )
        self.assertEqual(
            normalize_tts_text("On December 8, after 24 days of silence, telemetry returned."),
            "On December eighth, after 24 days of silence, telemetry returned.",
        )
        self.assertEqual(
            normalize_tts_text("How do you repair a 49-year-old computer from the 1970s? Open a file from 1981."),
            "How do you repair a forty-nine year old computer from the nineteen seventies? Open a file from nineteen eighty-one.",
        )

    def test_ordinal_dates_and_pause_tags_venera(self) -> None:
        self.assertEqual(
            normalize_tts_text("On March 1st, 1982, Soviet probe Venera 13 dropped its parachute."),
            "On March first, nineteen eighty-two, Soviet probe Venera 13 dropped its parachute.",
        )
        self.assertEqual(
            normalize_tts_text("Built to survive 32 minutes. [0.3s pause] Instead, it refused to die."),
            "Built to survive 32 minutes. Instead, it refused to die.",
        )
        import generate_audio
        chunks = generate_audio.parse_pause_chunks(
            "Passing minute 32... [0.3s pause] minute 60... [0.3s pause] minute 100."
        )
        self.assertEqual(
            chunks,
            [
                ("speech", "Passing minute 32..."),
                ("pause", 0.3),
                ("speech", "minute 60..."),
                ("pause", 0.3),
                ("speech", "minute 100."),
            ],
        )

    def test_metal_lead_heteronym(self) -> None:
        self.assertEqual(
            normalize_tts_text("Outside: 855 degrees—hot enough to melt lead. Pressure like three thousand feet underwater."),
            "Outside: 855 degrees — hot enough to melt led. Pressure like three thousand feet underwater.",
        )
        self.assertEqual(
            normalize_tts_text("Lead shielding protected the core, and this clue will lead us to the truth."),
            "Led shielding protected the core, and this clue will lead us to the truth.",
        )

    def test_space_proper_nouns_and_modifier_years(self) -> None:
        self.assertEqual(
            normalize_tts_text("A 1982 Soviet lander dropped on Venus, and by June 2018 NASA's rover stopped."),
            "A nineteen eighty-two Soviet lander dropped on Venus, and by June twenty eighteen Nasa's rover stopped.",
        )
        self.assertEqual(
            normalize_tts_text("On Christmas Day 2004, Huygens left for Titan; later Philae landed in Abydos."),
            "On Christmas Day two thousand four, Hoy-gunz left for Titan; later Fee-lay landed in Ah-bye-dose.",
        )
        self.assertEqual(
            normalize_tts_text("Philae's battery died before October 2026."),
            "Fee-lay's battery died before October twenty twenty-six.",
        )
        self.assertEqual(
            normalize_tts_text("On the way to Halley's Comet, Vega 2 preceded DAVINCI."),
            "On the way to Hal-eez Comet, Vay-guh 2 preceded da Vin-chee.",
        )


if __name__ == "__main__":
    unittest.main()
