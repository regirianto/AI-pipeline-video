---
trigger: model_decision
description: Apply whenever writing, editing, reviewing, or generating subtitles (.srt), burned-in captions, chapter_title banners, episode narration text (episodes/*.json), or subtitle assembly code (scripts/assemble_video.py).
---

# Subtitle & Anti-AI Writing Rules

Follow `ai-video-pipeline/SUBTITLE_RULES.md` whenever creating or updating subtitles, captions, or narration text:

1. **Zero AI-Style Dashes (Opsi 1):**
   - NEVER use em-dashes (`—`), en-dashes (`–`), or spaced hyphens (` - `) in `narration`, `.srt` subtitles, or `chapter_title` overlays. Use commas (`,`), periods (`.`), or colons (`:`) instead.
   - Keep standard English compound hyphens (`4,500-year-old`, `golden-hour`).
   - Avoid semicolons (`;`) and ellipsis spam (`...`) in Shorts captions.

2. **Anti-AI-Generated Style (Human Documentary Tone):**
   - Never use LLM clichés: `delve`, `tapestry`, `testament to`, `shrouded in mystery`, `hidden secrets`, `echoes through time`, `unveiling`, `unlock the mystery`, `remarkable journey`, `moreover`, `furthermore`, `indeed`, or *"not just X, but Y"* / *"it wasn't X—it was Y"*.
   - Write concrete, direct, evidence-first documentary English with natural sentence-length variety.

3. **Human-Editor Subtitle Chunking & Sync:**
   - Shorts `9:16`: `3–6` words/cue (max `6`, strictly `<= 9`). Landscape `16:9`: `5–9` words/cue.
   - Never leave dangling articles/prepositions (`a`, `an`, `the`, `to`, `of`, `in`, `for`, `with`, `from`, `by`) at the end of a cue; rely on `chunk_subtitle_text()` in `scripts/assemble_video.py` to keep natural phrases together.
   - Keep display numbers compact (`4,500-year-old`, `1994`, `2600 BCE`) in subtitles while `tts_text_normalizer.py` handles spoken audio (`VOICEOVER_RULES.md`).
   - Always sync timestamps from actual `ffprobe` audio durations; never hardcode cue timings.

4. **YouTube Shorts Safe Zone & Compact Font (MANDATORY for `9:16` Burned-in Captions):**
   - Use **`FontSize=13,Outline=1.8,MarginV=86,MarginL=16,MarginR=16`** (`PlayResY=288` = `29.9%` from bottom; NEVER `MarginV < 84` and NEVER `FontSize > 14` on portrait). Keeps captions to 1–2 compact lines in the **30–38% vertical band**—above YouTube Shorts bottom UI (`0–26%`) without blocking the center hero subject (`40–85%`).
