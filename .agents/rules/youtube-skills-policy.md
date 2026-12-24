---
trigger: always_on
description: Always enforce the local YouTube Creator Skills (.agents/skills/yt-*) and .agents/youtube/voice.md whenever analyzing, discussing, planning, scripting, titling, or auditing YouTube content.
---

# Mandatory YouTube Skills Policy

Follow `ai-video-pipeline/AGENTS.md` on EVERY content discussion, evaluation, ideation, scripting, packaging, SEO, or analytics request:

1. **Read `.agents/youtube/voice.md` first** before writing or critiquing any YouTube content.
2. **Always run the matching skill & Python tool** in `.agents/skills/yt-*` instead of eyeballing:
   - Ideation / niche demand / competitor outliers -> `yt-viral` (`swipe.py`) + `yt-plan`
   - Hooks & scripts -> `yt-script` (`hookscore.py`)
   - Titles & thumbnails -> `yt-package` (`title.py`)
   - Description & tags -> `yt-seo` (3-Query Test)
   - Shorts from Long-Form -> `yt-shorts` (`hookscore.py` on new opening line)
   - Chapters / Retention / Channel Audit -> `yt-chapters`, `yt-retention`, `yt-audit`
3. **Never blur tool output with personal opinion:** explicitly label what came from the skill tool (`hookscore.py`, `title.py`, `swipe.py`, etc.) vs. editorial/pipeline notes.
4. **Never invent data, view counts, or unverified facts**, and close creative/packaging runs with the skill gate: **Ship it, or change it?**
5. **Mandatory Pre-Flight QA + WAV Listen-Check before ANY Vast.ai GPU run:** Always run `python scripts/preflight_qa.py --episode <ep.json>` (`0` blocking errors) AND inspect/listen to every flagged WAV via `read_file` to catch Kokoro pronunciation bugs, overly long static Ken Burns holds, or negation triggers in positive prompts before spending GPU credits.
