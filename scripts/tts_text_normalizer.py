#!/usr/bin/env python3
"""
Natural English TTS Text Normalizer (Option B: Hundred-Style, zero dependencies).

Converts written numbers, calendar years, era years (BCE/BC/CE/AD), decades,
and hyphenated number compounds into natural spoken English for Kokoro-82M
(kokoro-onnx / espeak-ng) and Edge-TTS, while keeping original written text
intact for .srt and burned-in subtitles.

See VOICEOVER_RULES.md for full project specification.
"""

import re
from typing import List

ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
TENS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
]
DECADE_PLURAL = {
    1: "tens",
    2: "twenties",
    3: "thirties",
    4: "forties",
    5: "fifties",
    6: "sixties",
    7: "seventies",
    8: "eighties",
    9: "nineties",
}
SCALES = [
    (1_000_000_000_000, "trillion"),
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
]

ERA_MAP = {
    "BCE": "B C E",
    "BC": "B C",
    "CE": "C E",
    "AD": "A D",
}

ORDINAL_DAYS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
    16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth",
    21: "twenty-first", 22: "twenty-second", 23: "twenty-third", 24: "twenty-fourth",
    25: "twenty-fifth", 26: "twenty-sixth", 27: "twenty-seventh", 28: "twenty-eighth",
    29: "twenty-ninth", 30: "thirtieth", 31: "thirty-first",
}

_MONTHS_PATTERN = (
    r"January|February|March|April|May|June|July|August|September|October|November|December"
)


def _under_1000(n: int) -> str:
    parts: List[str] = []
    if n >= 100:
        parts.append(f"{ONES[n // 100]} hundred")
        n %= 100
    if n >= 20:
        ten = TENS[n // 10]
        rem = n % 10
        parts.append(f"{ten}-{ONES[rem]}" if rem else ten)
    elif n > 0:
        parts.append(ONES[n])
    return " ".join(parts)


def int_to_words(n: int) -> str:
    """Convert a non-negative integer into standard spoken English words."""
    if n < 0:
        return f"minus {int_to_words(-n)}"
    if n == 0:
        return "zero"
    parts: List[str] = []
    rem = n
    for scale_val, scale_name in SCALES:
        if rem >= scale_val:
            chunk = rem // scale_val
            rem %= scale_val
            parts.append(f"{_under_1000(chunk)} {scale_name}")
    if rem > 0:
        parts.append(_under_1000(rem))
    return " ".join(parts)


def quantity_to_words(n: int) -> str:
    """
    Option B spoken quantity:
      - 4-digit multiples of 100 (1100..9900, excluding exact thousands) -> hundred-style
        e.g. 4500 -> 'forty-five hundred', 2600 -> 'twenty-six hundred', 1500 -> 'fifteen hundred'
      - Exact thousands (4000 -> 'four thousand') and all other integers -> cardinal int_to_words.
    """
    if 1100 <= n <= 9900 and (n % 100 == 0) and (n % 1000 != 0):
        return f"{int_to_words(n // 100)} hundred"
    return int_to_words(n)


def decimal_to_words(whole_str: str, frac_str: str) -> str:
    whole_val = int(whole_str.replace(",", ""))
    frac_words = " ".join(ONES[int(ch)] for ch in frac_str)
    return f"{quantity_to_words(whole_val)} point {frac_words}"


def year_to_words(year: int) -> str:
    """Convert a calendar year into natural spoken English."""
    if year == 2000:
        return "two thousand"
    if 2001 <= year <= 2009:
        return f"two thousand {ONES[year % 100]}"
    if 2010 <= year <= 2099:
        return f"twenty {int_to_words(year % 100)}"
    if 1000 <= year <= 1999:
        if year == 1000:
            return "one thousand"
        hi, lo = divmod(year, 100)
        if lo == 0:
            return f"{int_to_words(hi)} hundred"
        if lo < 10:
            return f"{int_to_words(hi)} oh-{ONES[lo]}"
        return f"{int_to_words(hi)} {int_to_words(lo)}"
    if 100 <= year <= 999:
        hi, lo = divmod(year, 100)
        if lo == 0:
            return f"{int_to_words(hi)} hundred"
        if lo < 10:
            return f"{int_to_words(hi)} oh-{ONES[lo]}"
        return f"{int_to_words(hi)} {int_to_words(lo)}"
    return int_to_words(year)


def era_year_to_words(year: int) -> str:
    """Convert a historical era year (e.g. 2600 BCE, 476 AD, 44 BC) into natural spoken English."""
    if 1100 <= year <= 9900 and (year % 100 == 0) and (year % 1000 != 0):
        return f"{int_to_words(year // 100)} hundred"
    if year >= 2100 or (year >= 1000 and year % 1000 == 0):
        return int_to_words(year)
    return year_to_words(year)


def _replace_full_date(match: re.Match) -> str:
    month = match.group(1)
    day = int(match.group(2))
    year = int(match.group(3))
    return f"{month} {ORDINAL_DAYS[day]}, {year_to_words(year)}"


def _replace_month_day(match: re.Match) -> str:
    month = match.group(1)
    day = int(match.group(2))
    return f"{month} {ORDINAL_DAYS[day]}"


def _replace_era_year(match: re.Match) -> str:
    num_raw = match.group(1).replace(",", "")
    era_raw = match.group(2).replace(".", "").upper()
    year = int(num_raw)
    return f"{era_year_to_words(year)} {ERA_MAP[era_raw]}"


def _replace_decade(match: re.Match) -> str:
    century = int(match.group(1))
    tens_digit = int(match.group(2))
    if century == 20 and tens_digit == 0:
        return "two thousands"
    if tens_digit == 0:
        return f"{int_to_words(century)} hundreds"
    return f"{int_to_words(century)} {DECADE_PLURAL[tens_digit]}"


def _replace_year_range(match: re.Match) -> str:
    y1 = int(match.group(1))
    y2 = int(match.group(2))
    return f"{year_to_words(y1)} to {year_to_words(y2)}"


def _replace_between_years(match: re.Match) -> str:
    lead = match.group(1)
    y1 = int(match.group(2))
    conj = match.group(3)
    y2 = int(match.group(4))
    return f"{lead}{year_to_words(y1)}{conj}{year_to_words(y2)}"


def _replace_context_year(match: re.Match) -> str:
    lead = match.group(1)
    year = int(match.group(2))
    return f"{lead}{year_to_words(year)}"


def _replace_hyphen_compound(match: re.Match) -> str:
    num_raw = match.group(1)
    suffix = match.group(2).replace("-", " ").strip()
    if "." in num_raw:
        whole, frac = num_raw.split(".", 1)
        spoken = decimal_to_words(whole, frac)
    else:
        spoken = quantity_to_words(int(num_raw.replace(",", "")))
    return f"{spoken} {suffix}"


def _replace_comma_number(match: re.Match) -> str:
    num = int(match.group(1).replace(",", ""))
    return quantity_to_words(num)


def _replace_plain_hundred_4digit(match: re.Match) -> str:
    num = int(match.group(1))
    return quantity_to_words(num)


def _replace_decimal(match: re.Match) -> str:
    return decimal_to_words(match.group(1), match.group(2))


def _replace_metal_lead(match: re.Match) -> str:
    if match.group(1) is not None:
        word = "Led" if match.group(2)[0].isupper() else "led"
        return f"{match.group(1)}{word}"
    word = "Led" if match.group(3)[0].isupper() else "led"
    return f"{word}{match.group(4)}"


_RE_PAUSE_MARKER = re.compile(r"\[\s*\d+(?:\.\d+)?s\s+pause[^\]]*\]", re.IGNORECASE)
_RE_FULL_DATE = re.compile(
    rf"\b({_MONTHS_PATTERN})\s+([1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,\s*(1\d{{3}}|20\d{{2}})\b"
)
_RE_MONTH_DAY = re.compile(
    rf"\b({_MONTHS_PATTERN})\s+([1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\b"
)
_RE_ERA_YEAR = re.compile(r"\b(\d{1,2},\d{3}|\d{1,5})\s*(B\.?C\.?E\.?|B\.?C\.?|C\.?E\.?|A\.?D\.?)\b")
_RE_DECADE = re.compile(r"\b(1\d|20)(\d)0s\b")
_RE_YEAR_RANGE = re.compile(r"\b(1\d{3}|20\d{2})\s*[-–—]\s*(1\d{3}|20\d{2})\b")
_RE_BETWEEN_YEARS = re.compile(
    r"\b((?:between|from)\s+)(1\d{3}|20\d{2})(\s+(?:and|to)\s+)(1\d{3}|20\d{2})\b",
    re.IGNORECASE,
)
_RE_CONTEXT_YEAR = re.compile(
    rf"\b((?:in|from|to|since|by|until|circa|around|year|during|before|after|of|"
    rf"a|an|the|that|this|its|their|our|day|{_MONTHS_PATTERN})\s+)"
    r"(1\d{3}|20\d{2})\b"
    r"(?!\s*(?:years?|months?|days?|hours?|minutes?|seconds?|meters?|metres?|kilometers?|miles?|feet|tons?|tonnes?|"
    r"workers?|people|blocks?|stones?|dollars?|euros?|pounds?|degrees?|percent|%|million|billion|thousand|sols?)\b)",
    re.IGNORECASE,
)
_RE_HYPHEN_COMPOUND = re.compile(r"\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(-[A-Za-z]+(?:-[A-Za-z]+)*)\b")
_RE_COMMA_NUMBER = re.compile(r"\b(\d{1,3}(?:,\d{3})+)\b")
_RE_DECIMAL = re.compile(r"\b(\d+)\.(\d+)\b")
_RE_PLAIN_HUNDRED_4DIGIT = re.compile(r"\b([1-9][1-9]00)\b")
_RE_EM_DASH_GLUED = re.compile(r"(\w)[—–](\w)")
_RE_METAL_LEAD = re.compile(
    r"\b((?:melt|melted|melting|molten|solid|heavy|pure|liquid|toxic|dense|sheet|sheets\s+of|made\s+of)\s+)(lead)\b"
    r"|\b(lead)(\s+(?:shielding|shields?|pipes?|piping|weights?|bullets?|shot|paint|foil|plates?|lining|casing|blocks?|bars?|ingots?|metal|oxide))\b",
    re.IGNORECASE,
)

# Proper-noun phonetic guides for Kokoro-82M / espeak-ng (display subtitles stay original spelling)
_PROPER_NOUN_PHONETICS = [
    (re.compile(r"\bHuygens's\b"), "Hoy-gunz's"),
    (re.compile(r"\bHuygens'\b"), "Hoy-gunz'"),
    (re.compile(r"\bHuygens\b"), "Hoy-gunz"),
    (re.compile(r"\bPhilae's\b"), "Fee-lay's"),
    (re.compile(r"\bPhilae\b"), "Fee-lay"),
    (re.compile(r"\bAbydos\b"), "Ah-bye-dose"),
    (re.compile(r"\bAgilkia\b"), "Ah-gil-kee-ah"),
    (re.compile(r"\bNASA's\b"), "Nasa's"),
    (re.compile(r"\bDAVINCI\b"), "da Vin-chee"),
    (re.compile(r"\bHalley's\b"), "Hal-eez"),
    (re.compile(r"\bHalley\b"), "Hal-ee"),
    (re.compile(r"\bVega\b"), "Vay-guh"),
]


def strip_pause_markers(text: str) -> str:
    """Remove inline [0.3s pause] / [1.8s pause for ...] markers for clean display text."""
    return re.sub(r"\s+", " ", _RE_PAUSE_MARKER.sub(" ", text or "")).strip()


def normalize_tts_text(text: str) -> str:
    """Normalize written English narration into natural spoken text for Kokoro-82M / Edge-TTS."""
    out = strip_pause_markers(text)
    if not out:
        return out

    # 0. Calendar dates (November 14, 2026 -> November fourteenth, twenty twenty-six; December 8 -> December eighth)
    out = _RE_FULL_DATE.sub(_replace_full_date, out)
    out = _RE_MONTH_DAY.sub(_replace_month_day, out)

    # 1. Historical era years (2600 BCE, 476 AD, 44 BC)
    out = _RE_ERA_YEAR.sub(_replace_era_year, out)

    # 2. Decades (1980s, 1900s, 2000s)
    out = _RE_DECADE.sub(_replace_decade, out)

    # 3. Year ranges & contextual calendar years (1914-1918, in 1994, in 1905, in 2024)
    out = _RE_YEAR_RANGE.sub(_replace_year_range, out)
    out = _RE_BETWEEN_YEARS.sub(_replace_between_years, out)
    out = _RE_CONTEXT_YEAR.sub(_replace_context_year, out)

    # 4. Hyphenated number compounds (4,500-year-old, 66-million-year-old, 2.5-ton)
    out = _RE_HYPHEN_COMPOUND.sub(_replace_hyphen_compound, out)

    # 5. Standalone comma-separated numbers (4,500 -> forty-five hundred, 4,000 -> four thousand)
    out = _RE_COMMA_NUMBER.sub(_replace_comma_number, out)

    # 6. Decimals (3.14 -> three point one four)
    out = _RE_DECIMAL.sub(_replace_decimal, out)

    # 7. Unformatted 4-digit multiples of 100 (1500 blocks -> fifteen hundred blocks)
    out = _RE_PLAIN_HUNDRED_4DIGIT.sub(_replace_plain_hundred_4digit, out)

    # 8. Unspaced em/en dashes (system—and -> system — and) for clean Kokoro pause
    out = _RE_EM_DASH_GLUED.sub(r"\1 — \2", out)

    # 9. Heteronym disambiguation: metal 'lead' (/lɛd/) vs verb 'lead' (/liːd/)
    out = _RE_METAL_LEAD.sub(_replace_metal_lead, out)

    # 10. Proper-noun phonetic pronunciation guides for Kokoro-82M (subtitles remain unmodified)
    for pattern, phonetic in _PROPER_NOUN_PHONETICS:
        out = pattern.sub(phonetic, out)

    return out
