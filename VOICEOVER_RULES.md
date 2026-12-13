# Project Voiceover & TTS Rules (`ai-video-pipeline`)

All narration scripts, episode JSONs (`episodes/*.json`), and local TTS synthesis (`scripts/generate_audio.py`) in this repository MUST follow these rules so `Kokoro-82M` (`kokoro-onnx`) and `Edge-TTS` sound like a natural documentary narrator instead of spelling out digits or misreading dates.

---

## 1. Display Text vs. Spoken Text Separation

- **`narration` (Display Text):** Keep written English clean, concise, and standard (`"And one clue comes from a 4,500-year-old diary."`, `"In 1994..."`, `"circa 2600 BCE"`). This text drives `.srt` files and burned-in captions so on-screen text stays compact.
- **`tts_text` (Spoken Text):** `scripts/generate_audio.py` automatically runs `normalize_tts_text(narration)` from `scripts/tts_text_normalizer.py` before calling Kokoro-82M / Edge-TTS.
- **Manual Override (`"tts_text"`):** For tricky proper nouns, ancient names, or special emphasis (e.g., `"Khufu"` → `"Koo-foo"`, `"Merer"` → `"Meh-rer"`), add an optional `"tts_text"` field on the segment or shot in `episode.json`. Subtitles will still show `"narration"`.

---

## 2. Number & Year Pronunciation Rules (Option B: Hundred-Style)

`kokoro-onnx` (`espeak-ng`) splits comma-formatted numbers attached to hyphens (turning `4,500-year-old` into *"four, five hundred year old"*) and reads years robotically (`1994` → *"nineteen hundred ninety four"*). The normalizer enforces natural English spoken forms:

| Category | Written (`narration`) | Spoken (`tts_text`) |
|---|---|---|
| 4-digit multiples of 100 (`1,100`–`9,900`, excl. exact thousands) | `4,500-year-old diary` | `forty-five hundred year old diary` |
| 4-digit multiples of 100 (standalone) | `1,500 blocks`, `4,500` | `fifteen hundred blocks`, `forty-five hundred` |
| Exact thousands | `4,000 workers`, `10,000` | `four thousand workers`, `ten thousand` |
| Non-hundred 4-digit numbers | `4,520 blocks` | `four thousand five hundred twenty blocks` |
| Era years (`BCE` / `BC` / `CE` / `AD`) | `circa 2600 BCE`, `476 AD`, `44 BC` | `circa twenty-six hundred B C E`, `four seventy-six A D`, `forty-four B C` |
| Calendar years (`1000`–`1999`) | `in 1994`, `in 1905`, `in 1900` | `in nineteen ninety-four`, `in nineteen oh-five`, `in nineteen hundred` |
| Calendar years (`2000`–`2099`) | `in 2000`, `in 2008`, `in 2024` | `in two thousand`, `in two thousand eight`, `in twenty twenty-four` |
| Year ranges | `1914–1918` | `nineteen fourteen to nineteen eighteen` |
| Decades | `1980s`, `1900s`, `2000s` | `nineteen eighties`, `nineteen hundreds`, `two thousands` |
| Hyphenated compounds | `66-million-year-old`, `2.5-ton` | `sixty-six million year old`, `two point five ton` |
| Decimals | `3.14` | `three point one four` |

---

## 3. Prosody, Pacing & Kokoro-82M Standards

- **Preferred voices:** `am_michael` (authoritative US documentary), `bm_george` (classic UK documentary).
- **Natural speed:** `0.95`–`1.00` (default `0.97` for Shorts, `0.94`–`0.95` for long-form documentaries). Never speed up voiceover unnaturally to force a fixed duration; let actual `ffprobe` WAV duration drive visual timing.
- **Punctuation for natural breath:**
  - Use short, clean sentences (1–2 clauses per segment in Shorts).
  - Avoid unspaced em-dashes (`word—word`); the normalizer inserts spacing (`word — word`) so Kokoro pauses cleanly instead of gluing words together.
  - Avoid raw symbols (`%`, `&`, `$`, `~`, `°C`) in `narration` without verifying spoken output; prefer words (`percent`, `and`, `degrees Celsius`) when in doubt.

---

## 4. Mandatory Pre-Render Audio QA Checklist

Before renting any Vast.ai GPU for a new episode:
1. Run `python scripts/generate_audio.py --episode episodes/<episode>.json`.
2. Inspect every `[TTS-NORM]` line printed in the console to verify numbers, years, and acronyms expanded as intended.
3. Verify `outputs/<episode>/audio_manifest.json` durations via `ffprobe` (all segments within natural pacing, no unexpected clamps).
4. Spot-check WAV files containing years, large numbers, or historical/scientific proper nouns; add `"tts_text"` override in `episode.json` if any word sounds off.
