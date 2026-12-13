---
trigger: model_decision
description: Apply whenever writing, planning, structuring, or reviewing documentary scripts, hooks, storyboards, or episode JSONs (episodes/*.json) for either Long-Form (8-12 min) or YouTube Shorts (45-60 sec).
---

# Documentary Script Retention Rules

Follow `ai-video-pipeline/SCRIPT_RETENTION_RULES.md` (alongside `VOICEOVER_RULES.md` and `SUBTITLE_RULES.md`) whenever designing or writing documentary episodes:

1. **Anti-Ensiklopedia Storyteller Persona:**
   - Write like a cinematic historical/science thriller storyteller, never like a Wikipedia article or textbook.
   - Never open with a greeting, intro, or dry date dump (`"On [date], an event occurred..."`). Start *in media res* with sensory tension and immediate stakes.

2. **Mandatory 4-Phase Retention Structure:**
   - **Hook (In Media Res + Open Loop):** Drop straight into the crisis/mystery and plant an unanswered question held until the payoff (never spoil the solution in the hook).
   - **Context & Stakes:** Establish time, place, and why it matters.
   - **Escalation + Pattern Interrupt:** Build tension (Complication -> Turning Point / Twist). Insert a **Pattern Interrupt** (sharp rhetorical question, perspective shift, or archival/data visual) every `100–150` words in Long-Form (`8–12m`), or at the ~50% mark in Shorts (`45–60s`).
   - **Payoff & Abrupt Ending:** Answer the Open Loop and stop immediately on one unforgettable lingering thought. NEVER add cliché outros (*"Thanks for watching, like and subscribe"*) unless explicitly requested by the user.

3. **Fact & Pipeline Compliance:**
   - Verify all dates, names, and claims in `research_notes.md` (flag any uncertain fact `[VERIFY_FACT]` during drafting, resolve before audio/video generation).
   - Use periods and commas (never em-dashes `—` or ellipsis spam `...`) for natural `Kokoro-82M` pauses and clean human-edited subtitles.
   - Map every scene to `episodes/*.json` (`narration`, `generate_keyframe_prompt`, `prompt`, `mode` = `i2v_14b`/`kenburns`, `sfx_prompt`).
