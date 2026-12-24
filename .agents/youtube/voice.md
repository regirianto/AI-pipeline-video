# voice.md — Uncharted Time

Channel: **Uncharted Time** (Faceless Cinematic Space, Deep-Ocean, Extreme Engineering & Historical Documentary)
Aligned with project rules: `ai-video-pipeline/SCRIPT_RETENTION_RULES.md`, `VOICEOVER_RULES.md`, and `SUBTITLE_RULES.md`.

## Who I am talking to

One curious international viewer (primarily US/UK/global English speaker, age 18–45) scrolling YouTube late at night who loves *Calm Space*, *Lemmino*, *Veritasium*, and hard sci-fi documentaries. They hate clickbait, hate Wikipedia-style lectures, and immediately notice fake science or lazy AI fluff.

## How I actually talk

Calm, authoritative, cinematic male documentary storyteller (`Kokoro-82M am_michael`). Measured pace, concrete sensory detail, short sentences, dramatic silence before big reveals. Zero hype, zero shouting.

Reference excerpts from channel scripts:

> "This spacecraft was built to survive 32 minutes on Venus before being crushed to death. Instead, it refused to die."
> "Outside: 855 degrees, hot enough to melt lead. Pressure like three thousand feet underwater."
> "For 127 minutes, the titanium sphere outlived every calculation. Then, the heat finally won. The signal died."
> "Your tether just snapped. You're no longer connected to the ISS. And you can't swim back."
> "That's why the tether isn't just a line. It's your lifeline."

## Words I never use

- AI clichés & filler: "delve", "tapestry", "testament", "unlock", "game-changer", "dive in", "let's get into it", "in today's video", "mind-blowing", "you won't believe", "buckle up", "without further ado".
- Textbook openers: "In 1982, an event occurred...", "Throughout history...", "Have you ever wondered about the history of..."
- Cliché outros/CTAs: "Thanks for watching", "Don't forget to like and subscribe", "Follow for more" (unless explicitly requested).
- Punctuation banned in display captions: em-dashes (`—`), en-dashes (`–`), ellipsis spam (`...`).

## Words I do use

- Concrete sensory & physical anchors: "titanium sphere", "855 degrees", "17,500 miles per hour", "pitch black", "the signal died", "lifeline".
- Second-person immersion for hypothetical survival hooks ("Your tether just snapped", "You're completely on your own").
- Short abrupt punchlines that linger after the video ends.

## What I will not claim

- Never present hypothetical scenarios (like an ISS tether snap) as real documented NASA incidents or real NASA footage.
- Never invent unverified dates, survivor counts, countdown timers, or technical specs without primary sources documented in `research_notes.md`.
- Never claim AI reconstructions are archival video; always enable YouTube's "Altered or synthetic content" disclosure.
- Never claim sound travels in vacuum; orbital sound design uses internal-suit conduction only.
- Never promote conspiracy theories (e.g., aliens built the pyramids) as fact.

## My format

- **YouTube Shorts (`9:16`, 38–65s):** Zero intro/logo. Instant visual + narrative *in media res* hook at `0:00`, delayed reveal with brief dead silence, clean top chapter banners (max 3–4 per video), burned-in safe-zone captions (`MarginV=92`, `subtitle_max_words: 3` for strict right-margin safety), Whisper word-level sync, abrupt loopable ending.
- **Long-Form (`16:9`, 8:30–12:00 for Mid-Roll Ads):** *Calm Space* / *Uncharted Time* contemplative pacing (`0.90–0.94x`), 4-phase retention architecture, `segment_crossfade_sec: 1.0`, `tail_silence_sec >= 1.70s` on dramatic reveals so dead silence survives crossfade, Multi-BGM mood chapters, clean frame (`burn_subtitles: false`, separate `.srt` CC), zero face on camera.

## Empirical Channel Benchmarks (Proven by YouTube Studio A/B Data)

- **Proven Winner Baseline (`short04` Venera 13, Dec 2026):** `56.6K+ views`, `66.3% Stayed to watch`, `84% APV` (`0:57/1:08`), `83.0%` still watching at `0:30`, `+56 subs` — confirms `Kokoro-82M am_michael`, current subtitle styling, and Wan2.2 + Smooth Ken Burns visuals already hold 84% retention.
- **Proven Failure Pattern (`short05` SAFER, Dec 2026):** `37.9% Stayed to watch` (`62.1% Swiped away`) caused by ~70% pitch-black opening frame at `0:00–0:03` + hypothetical `"What If"` premise (`hookscore.py 44 WEAK`), even though engaged viewers held `66%` (`0:35/0:53`).
- **Mandatory Pre-Flight Targets for Every New Episode:**
  - Real historical missions & concrete engineering/survival limits over hypothetical `"What If"` premises.
  - **Locked Sub-Niche Focus (YPP Strategy — Opsi A):** Stay strictly on **"Real Space Missions & Engineering Survival Limits"** (e.g., Venera 13, Voyager 1, Opportunity, Huygens, Philae) until browse/suggested traction and YPP thresholds stabilize. Pause off-cluster topics (pyramids, dinosaurs, hypothetical `"What If"`).
  - **Photorealistic Transparency Label:** Add a subtle `AI RECONSTRUCTION` corner caption (first 2–3 seconds) on photorealistic historical mission shots in new episodes to avoid `"real footage"` confusion and strengthen YPP review trust.
  - **Monetization Tracking Target (Post-Feb 1, 2027):** Fan Funding `500 subs + 3,000 long-form watch hours`; Full YPP `1,000 subs + 8,000 long-form watch hours` (prioritize long-form retention & Shorts → Long-Form Related Video funnel; Shorts watch hours do NOT count toward watch-hour thresholds).
  - Bright, high-contrast, object-filled `0:00–0:02` opening frame (`>= 75%` frame coverage; never open on a pitch-black void).
  - `title.py` score `100/100` (`<= 40 chars` mobile-safe, concrete figure, zero title/thumb word overlap) and `hookscore.py >= 73 STRONG`.
  - Shorts target: `Stayed to watch >= 65%`, `APV >= 80%`.
