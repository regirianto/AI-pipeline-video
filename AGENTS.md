# AGENTS.md — Uncharted Time AI Video Pipeline

> Mandatory operating rules for any AI agent working in this repository on **content strategy, ideation, scriptwriting, reviews, titles, thumbnails, SEO, Shorts repurposing, or channel analytics**.

---

## 1. Mandatory YouTube Skills Policy (ALWAYS ON)

Whenever the user asks to **analyze, brainstorm, evaluate, discuss, script, title, package, optimize, repurpose, or audit** any YouTube content (Shorts or Long-Form), you **MUST** use the local YouTube Creator Skills in `.agents/skills/yt-*` and run their actual Python tools instead of eyeballing or guessing.

### Step 0 — Read Channel Voice First
Before writing or critiquing ANY content, read:
- `.agents/youtube/voice.md` (Uncharted Time persona, banned words, scientific/editorial guardrails)
- Also comply with `SCRIPT_RETENTION_RULES.md`, `VOICEOVER_RULES.md`, and `SUBTITLE_RULES.md`.

### Step 1 — Mandatory Skill & Tool Routing

| User Intent / Task | Mandatory Skill | Required Tool Command (Run Before Answering) |
|---|---|---|
| Topic ideas, "what next?", competitor/niche demand, why a video blew up | `.agents/skills/yt-viral/SKILL.md` | `python .agents/skills/yt-viral/swipe.py <collected.json> --min 2.0` |
| Weekly/monthly upload plan, content calendar, format mix | `.agents/skills/yt-plan/SKILL.md` | Apply `1 Anchor Long-Form (8:30–10:00) + 3 Shorts + 1 cheap follow-up` |
| Writing or evaluating a script, storyboard, or opening hook | `.agents/skills/yt-script/SKILL.md` | `python .agents/skills/yt-script/hookscore.py <hooks.txt \| --hook "...">` |
| Title ideas, thumbnail text, CTR critique, renaming, packaging | `.agents/skills/yt-package/SKILL.md` | `python .agents/skills/yt-package/title.py --title "..." --thumb "..."` |
| Description, tags, search visibility, upload metadata | `.agents/skills/yt-seo/SKILL.md` | Run 3-Query Test (queries must appear in Title + first 2 description lines; max 15 tags) |
| Cutting Shorts from a Long-Form video | `.agents/skills/yt-shorts/SKILL.md` | Pick self-contained 20–55s spans + lint NEW first line via `hookscore.py` |
| Generating YouTube chapters / timestamps | `.agents/skills/yt-chapters/SKILL.md` | `python .agents/skills/yt-chapters/chapters.py <transcript.srt>` |
| Reviewing rough cut / pacing / edit feedback | `.agents/skills/yt-edit/SKILL.md` | Cut-list with exact timecodes + rationale |
| Analyzing retention drop-offs / AVD | `.agents/skills/yt-retention/SKILL.md` | `python .agents/skills/yt-retention/retention.py <retention.csv> --duration <sec>` |
| Auditing channel / 30-day performance | `.agents/skills/yt-audit/SKILL.md` | `python .agents/skills/yt-audit/audit.py <export.csv>` |
| Replying to viewer comments / spotting follow-up ideas | `.agents/skills/yt-comment/SKILL.md` | Triage comments + extract next-video angles |
| Post-assembly video QA, safe-zone overlay check, 16:9→9:16 Shorts cut/reframe, graphics, loudness/platform export | `.agents/skills/ffmpeg-skill/SKILL.md` | `python .agents/skills/ffmpeg-skill/scripts/<tool>.py` (`check.py`, `look.py --safe shorts`, `cut.py`, `fit.py`, `caption.py`, `graphics.py`, `loudness.py`, `export.py`) |

---

## 2. Strict Evidence & Honesty Guardrails

1. **Separate Tool Results from Editorial Opinion:**
   - NEVER present subjective LLM opinions as if they came from a skill tool.
   - Always label clearly:
     - **Hasil Tool Skill** (exact score/output from `hookscore.py`, `title.py`, `swipe.py`, `retention.py`, `audit.py`, `chapters.py`), vs.
     - **Catatan Editorial / Pipeline** (visual feasibility, GPU cost, channel cluster fit).
2. **Never Invent Metrics or Facts:**
   - Never fabricate view counts, multiples, retention percentages, dates, or scientific claims.
   - Verify all science/history facts against primary sources (e.g., NASA, ESA, peer-reviewed papers) in `outputs/<episode_id>/research_notes.md`.
3. **Always Respect the Gate:**
   - Skills draft; the user publishes. End every packaging, script, SEO, or content-plan deliverable with: **`Ship it, or change it?`**
4. **Disclosure & Integrity:**
   - Never claim AI reconstructions are real archival/NASA footage. Always mark `Altered or synthetic content: YES` in upload metadata.

---

## 3. GPU & Production Pipeline Guardrails

- **Mandatory $0 Pre-Flight QA Gate (BEFORE renting ANY Vast.ai GPU!):**
  1. Run `python scripts/preflight_qa.py --episode episodes/<episode_id>.json` after `generate_audio.py` and fix ALL blocking errors (`error_count == 0`):
     - Zero Ken Burns shots exceeding safe hold cap (`<= 14.5s` long-form, `<= 8.5s` shorts) and zero `i2v_14b` clamping overflows (`<= 5.06s`).
     - Zero `"IMAX"` watermark triggers or negative phrases (`no fire`, `zero lava`, `zero ocean`, `zero sun`, etc.) inside positive keyframe/motion prompts.
     - Every `tail_silence_sec` satisfies `>= segment_crossfade_sec + 0.50s`.
     - Zero unnormalized raw 4-digit calendar years left in `normalize_tts_text()`.
  2. **Mandatory Direct WAV Audio Listen-Check:** Use `read_file` directly on EVERY WAV listed under `mandatory_wav_listen_check` (all segments containing spacecraft/foreign proper nouns, rare dates, or heteronyms) to verify by ear that Kokoro-82M pronounced every name and year naturally before Stage A! Fix any mispronunciation in `scripts/tts_text_normalizer.py` + add a unit test, then re-listen to verify.
  3. Review `HERO_WITHOUT_SUBJECT_REF` warnings and add commercial-safe `subject_refs` (NASA JPL Public Domain or custom Banana3 refs — never ESA `CC BY-SA` / `NC` directly) for recurring hero spacecraft before Stage A.
- **Never spin up Vast.ai GPU instances** without explicit user approval and a clear cost estimate.
- After any Vast.ai run (Stage A or Stage B), always verify `python scripts/vast_manager.py --status` reports `Total: 0 instances`.
- Keep unit tests passing (`python -m unittest discover -s tests -v`) after any code change in `scripts/`.
