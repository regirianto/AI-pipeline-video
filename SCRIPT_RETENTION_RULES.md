# Project Script Retention Rules (`ai-video-pipeline`)

All documentary scripts and `episodes/*.json` files in this repository MUST follow this high-retention storytelling architecture, harmonized with [VOICEOVER_RULES.md](file:///D:/Regi/test-anim/blender-3d-animation-video/ai-video-pipeline/VOICEOVER_RULES.md) and [SUBTITLE_RULES.md](file:///D:/Regi/test-anim/blender-3d-animation-video/ai-video-pipeline/SUBTITLE_RULES.md).

---

## 1. Persona & Golden Rule (Anti-Ensiklopedia)

- **Persona:** Cinematic historical/science thriller storyteller — immersive, tense, mysterious, yet 100% factually grounded.
- **Anti-Ensiklopedia Rule:** NEVER open with a textbook or Wikipedia summary (*"On November 14, 2026, an event occurred..."* or *"In 1518, there was a phenomenon known as..."*). Drop the viewer straight into the place, moment, and tension.
- **Fact Verification:** Mark any unverified date, name, or number `[VERIFY_FACT]` during drafting, verify via credible primary/academic sources, and document every claim in `research_notes.md` before producing audio or video.

---

## 2. 4-Phase Retention Architecture

### A. Long-Form Mini-Documentary (`8–12 min` | `1,200–1,800 words` | `16:9`)
1. **Fase 1 — Hook (*In Media Res* & *Open Loop*, `0:00–0:30` | `75–90 words`):**
   - Throw the viewer straight into the strangest, most urgent, or most dramatic moment.
   - Use concrete sensory detail (sound, light, silence, weather, physical strain).
   - Plant an **Open Loop** (unanswered mystery/question held until Fase 4).
   - Zero greetings, zero self-intro, zero subscribe prompt.
2. **Fase 2 — Context & Stakes (`0:30–2:00` | `200–250 words`):**
   - Now establish time, place, and stakes (what could be lost forever).
   - End with a curiosity bridge into Act 1.
3. **Fase 3 — 3-Act Escalation (`2:00–8:30` | `800–1,200 words`):**
   - **Act 1 (Setup):** First anomalies/clues appear.
   - **Act 2 (Complication):** Situation worsens; initial assumptions fail; new obstacle appears.
   - **Act 3 (Turning Point / Twist):** Surprising archival discovery, reversal, or peak tension.
   - **Mandatory Pattern Interrupt (every `100–150 words` / `30–45s`):** Perspective shift, archival artifact/map/data visual, or sharp short rhetorical question.
4. **Fase 4 — Climax, Payoff & Abrupt Ending (`8:30–End` | `150–200 words`):**
   - Resolve the Fase 1 **Open Loop** cleanly.
   - End with one unforgettable **lingering thought** (or real ongoing mystery).
   - **Abrupt Ending:** Stop immediately on the final punchline. NEVER add cliché outros (*"Thanks for watching, don't forget to like and subscribe"*).

### B. YouTube Shorts Adaptation (`45–60 sec` | `110–145 words` | `9:16`)
Compressed 4-phase rhythm across 8–10 tight segments (`4–6s` each):
1. **Hook (`0:00–0:04`):** 1 punchy *In Media Res* sentence (`<= 14 words`) — instant stakes, zero date-dump opener.
2. **Context & Open Loop (`0:04–0:16`):** Time/location + core obstacle/question (do NOT spoil the twist or solution yet).
3. **Escalation + Mid-Video Pattern Interrupt (`0:16–0:38`):** Complication → sharp mid-video question/perspective shift (~50% mark) → surprising turning point / archival clue.
4. **Climax, Payoff & Abrupt Ending (`0:38–0:55`):** Resolution of the Open Loop + sharp final lingering thought. No cliché CTA unless explicitly requested by the user.

---

## 3. Alignment with Voiceover & Subtitle Rules

- **Pauses (Important):** Use short sentences, commas (`,`), and clean periods (`.`) for natural `Kokoro-82M` breathing pauses. Do **NOT** use ellipsis spam (`...`) or em-dashes (`—`) in `narration` (per `SUBTITLE_RULES.md`).
- **Numbers & Dates:** Write clean display text in `narration` (`November 14, 2026`, `4,500-year-old`, `1981`); `scripts/tts_text_normalizer.py` converts them to natural spoken English automatically (`VOICEOVER_RULES.md`).
- **Scene-to-Pipeline Mapping (`episodes/*.json`):**
  - `narration` ← Spoken script (display form)
  - `generate_keyframe_prompt` + `prompt` ← `VISUAL_PROMPT` (photorealistic 35mm documentary style)
  - `mode` ← `MOTION_TYPE` (`i2v_14b` for Hook, Turning Point, Climax & hero shots; `kenburns` for archival/static maps in long-form)
  - `sfx_prompt` + `sfx_volume` ← `SFX_AMBIENCE` (`MMAudio` video-to-audio)

---

## 4. Pre-Production Self-Check Checklist

- [ ] Does the opening `0–4s` (Shorts) or `0–30s` (Long-Form) start *in media res* with zero greeting or encyclopedia opener?
- [ ] Is an **Open Loop** planted early and held until the payoff (not spoiled in the hook)?
- [ ] Is there a **Pattern Interrupt** (every `100–150` words in Long-Form, or at ~50% mark in Shorts)?
- [ ] Are all dates, names, and technical claims verified in `research_notes.md` (zero `[VERIFY_FACT]` tags remaining)?
- [ ] Does the script end on a sharp **Abrupt Ending** with zero cliché outro/CTA and zero AI em-dashes/clichés?
