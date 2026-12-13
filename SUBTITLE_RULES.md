# Project Subtitle & Anti-AI Writing Rules (`ai-video-pipeline`)

All narration scripts, `.srt` subtitles, burned-in captions, and on-screen `chapter_title` banners in this repository MUST follow these rules so videos look 100% human-edited (BBC / National Geographic / PBS NOVA style) and never look AI-generated.

---

## 1. Zero AI-Style Punctuation (Opsi 1)

- **NEVER use em-dashes (`—`) or en-dashes (`–`)** in `narration`, `.srt` subtitles, or `chapter_title` banners. Em-dashes glued to words (`system—and`, `detail—remains`) are the #1 visual giveaway of AI-generated scripts.
  - Replace clause em-dashes with commas (`,`) or periods (`.`).
  - Replace banner em-dashes (`RAMP THEORY — EXACT DESIGN UNKNOWN`) with colons (`RAMP THEORY: EXACT DESIGN UNKNOWN`).
- **NEVER use spaced hyphens (` - `)** as clause separators.
- **KEEP standard English compound hyphens** where grammatically natural (`4,500-year-old`, `golden-hour`, `long-term`).
- **Avoid semicolons (`;`) and ellipsis spam (`...`)** in vertical YouTube Shorts captions; split into crisp short sentences or clean comma clauses.
- `scripts/assemble_video.py` enforces this automatically via `sanitize_subtitle_text()` and `sanitize_overlay_title()`.

---

## 2. Anti-AI-Generated Writing Rules (Zero LLM Clichés)

Write like a real documentary editor, not a chatbot:
- **Banned AI clichés & filler:**
  - `delve`, `tapestry`, `testament to`, `unveiling`, `unlock the mystery`, `shrouded in mystery`, `hidden secrets`, `echoes through time`, `remarkable journey`, `fascinating`, `in a world where`, `at the end of the day`, `moreover`, `furthermore`, `indeed`, `it's worth noting`.
  - Avoid the overused AI contrast template: *"It wasn't just X—it was Y"* / *"Not only X, but also Y"*.
- **Use concrete, active documentary language:**
  - Lead with evidence, places, names, and physical actions (*"At Giza, archaeologists uncovered a workers' town with bakeries and workshops."*).
  - Vary sentence rhythm naturally (mix short punchy 3–5 word lines with clear 10–14 word factual statements).

---

## 3. Human-Editor Subtitle Chunking & Timing

- **Words per cue:**
  - Vertical `9:16` Shorts: target `3–6` words per cue (strictly `<= 9`).
  - Landscape `16:9` Documentaries: target `5–9` words per cue.
- **No dangling tail words:** Never end a subtitle cue on an orphaned article or preposition (`a`, `an`, `the`, `to`, `of`, `in`, `on`, `at`, `for`, `with`, `from`, `by`, `and`, `or`) when avoidable. Push it into the next cue so every cue reads as a natural phrase:
  - Bad: `Did ancient Egyptians really build the` / `pyramids?`
  - Good: `Did ancient Egyptians really build` / `the pyramids?`
- **Display text vs. TTS spoken text:** Keep numbers compact in subtitles (`4,500-year-old diary`, `2600 BCE`, `1994`) while `scripts/tts_text_normalizer.py` handles natural spoken English for voiceover (`VOICEOVER_RULES.md`).
- **Exact timing:** Always sync `.srt` cues to actual `ffprobe` WAV durations; never estimate or hardcode timings.

---

## 4. Visual Safe Zones & Readability

- **Burned-in captions (YouTube Shorts `1080x1920`):**
  - **Vertical Safe Zone & Compact Size (MANDATORY):** Use **`FontSize=13,Outline=1.8`** at **`MarginV=86`** (`PlayResY=288` = `29.9%` from bottom; NEVER `< 84` and NEVER `FontSize > 14` on portrait). This keeps captions to **1–2 compact lines** inside the **30–38% vertical band**, cleanly above the YouTube Shorts bottom UI (`0–26%`) while leaving the center hero subject (`40–85%`) unobstructed.
  - **Horizontal Safe Zone:** Set `MarginL=16,MarginR=16` so lines stay clear of the right-side Like/Comment/Share button column.
  - **Contrast:** Bold white sans-serif with crisp dark outline (`Outline=1.8,Shadow=1`).
- **Top `chapter_title` banners:** Short uppercase labels in upper safe zone (`y=110`), max 2 lines, zero em-dashes, cleanly separated from captions.
- **QA check:** Always inspect generated `.srt` and at least 2 rendered frames before publishing to confirm captions sit cleanly in the 30–35% vertical safe zone.
