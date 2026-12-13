---
trigger: model_decision
description: Apply whenever writing, editing, or generating voiceover narration scripts, episode JSONs (episodes/*.json), or TTS audio synthesis code (scripts/generate_audio.py, scripts/tts_text_normalizer.py).
---

# Voiceover & TTS Generation Rules

Follow `ai-video-pipeline/VOICEOVER_RULES.md` whenever creating or updating episode narration or TTS audio:

1. **Keep Display vs. Spoken Text Separate:**
   - Write clean, compact display English in `episode.json` `"narration"` (e.g., `"4,500-year-old diary"`, `"2600 BCE"`, `"in 1994"`) so `.srt` and burned-in captions stay readable.
   - Rely on `scripts/tts_text_normalizer.py` (`normalize_tts_text`) inside `scripts/generate_audio.py` to convert written numbers/years into spoken English automatically.
   - Add an explicit `"tts_text"` field on a segment/shot only when a proper noun or rare term needs manual phonetic guidance (e.g., `"Khufu"` -> `"Koo-foo"`).

2. **Spoken Number & Year Standard (Option B — Hundred-Style):**
   - 4-digit multiples of 100 (`1,100`–`9,900`, excluding exact thousands): hundred-style (`4,500-year-old` -> `forty-five hundred year old`, `2600 BCE` -> `twenty-six hundred B C E`).
   - Exact thousands (`4,000`) and non-hundred 4-digit numbers (`4,520`): cardinal (`four thousand`, `four thousand five hundred twenty`).
   - Calendar years (`1000`–`2099`): natural spoken years (`1994` -> `nineteen ninety-four`, `1905` -> `nineteen oh-five`, `1900` -> `nineteen hundred`, `2000` -> `two thousand`, `2008` -> `two thousand eight`, `2024` -> `twenty twenty-four`).
   - Decades: `1980s` -> `nineteen eighties`, `1900s` -> `nineteen hundreds`, `2000s` -> `two thousands`.
   - Always expand hyphenated number compounds with spaces (`66-million-year-old` -> `sixty-six million year old`) so `Kokoro-82M` / `espeak-ng` never splits on commas or glues phonemes.

3. **Mandatory Verification:**
   - Run `python scripts/generate_audio.py --episode <path>` and inspect `[TTS-NORM]` log output before rendering video.
   - Never force-compress audio speed to hit a target duration; use `am_michael` / `bm_george` at `0.94`–`1.00` speed and let `ffprobe` duration drive visual timing.
