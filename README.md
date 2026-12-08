# AI 3D Animation & Documentary Video Pipeline (Vast.ai Ephemeral Open-Source Stack — v2.6)

Unified, story-agnostic pipeline for creating **YouTube Documentaries (`~$0.30–$0.45` / 3-min video)** and **Pixar-style 3D Animated Series (`~$0.80–$1.20` / 3-min video)** using **ephemeral on-demand Vast.ai GPUs** (`$0` idle cost).

Read the full product & technical specification in [PRD.md](./PRD.md).

## Key Features (v2.5)
- **Dual-Format Support (Same Repo):**
  - **Documentary Mode (`segments`):** Continuous narration (10–30s per segment) flowing smoothly across multi-clip B-roll (`≤ 5s` each, preventing Wan2.2 OOM/drift).
  - **Cartoon / Character Mode (`shots`):** Per-shot `t2v`, `i2v`, and `s2v` lip-sync.
- **Hybrid `$0` GPU Visual Modes:** Combine **`kenburns`** (Flux keyframe or user image → smooth supersampled FFmpeg zoom/pan) and **`stock`** (`video_ref` archival/local clips) with **`Wan2.2-TI2V-5B`** hero motion shots to cut GPU cost by **50–70%**.
- **Local `$0` Voiceover & `audio_ref`:** Generate English narration locally via `Edge-TTS` / `Kokoro-82M` with `speed` control, OR supply your own human/ElevenLabs recording via `"audio_ref"`.
- **4-Layer Broadcast Audio + Frame-Synced SFX (`v2.6`):**
  - **AI Video-to-Audio (`MMAudio`, MIT):** Set `"sfx_prompt"` on `t2v`/`i2v` visuals to auto-generate frame-synced footsteps, meteor impacts, & foley (`~$0.002`/clip, lazy-downloaded only when used!).
  - **Local `$0` SFX (`sfx_ref` / `sfx_events`):** Layer studio CC0 `.wav`/`.mp3` files at exact `offset_sec` timestamps.
  - **Auto Sync & Mastering:** `atempo` locks MMAudio SFX even when video stretches, gentle SFX ducking + **`sidechaincompress` BGM ducking** + YouTube **`-14 LUFS` `loudnorm`** + **phrase-chunked `.srt` subtitles** (`≤ 9` words/cue).
- **Bulletproof Cost Guards:** Local `finally: destroy_instance()` + in-container **Vast.ai REST API DELETE watchdog**, `disk_space >= 120 GB`, `inet_down_cost <= $0.005/GB`, lazy `REQUIRED_MODES`, preflight `GET /object_info`, and idempotent `manifest.json` resume.

## Quick Start: 3-Minute Documentary Workflow

### 0. One-Time Local Setup
```powershell
cd ai-video-pipeline
pip install -r requirements.txt edge-tts
$env:VAST_API_KEY = "YOUR_VASTAI_API_KEY"
vastai set api-key $env:VAST_API_KEY
```

### 1. Plan & Generate Narration Locally (`$0`)
```powershell
# Preview segment durations & frame allocations (dry-run):
python scripts/generate_audio.py --episode episodes/doc01_deep_ocean_template.json --dry-run

# Synthesize English narration WAVs + audio_manifest.json (listen & verify pacing first!):
python scripts/generate_audio.py --episode episodes/doc01_deep_ocean_template.json --engine edge_tts
```

### 2. Validate & Check Lazy GPU Plan (`$0`)
```powershell
python scripts/run_episode.py --episode episodes/doc01_deep_ocean_template.json --validate-only
python scripts/vast_manager.py --episode episodes/doc01_deep_ocean_template.json --stage keyframes --dry-run
python scripts/vast_manager.py --episode episodes/doc01_deep_ocean_template.json --stage animate --dry-run
```
*(Notice: for documentaries without `s2v`, Vast.ai automatically skips downloading the 15 GB `Wan2.2-S2V-14B` model!)*

### 3. Run Ephemeral GPU Stages on Vast.ai
```powershell
# Stage A: Generate Flux images for kenburns/i2v (~3-6 min, auto-destroys GPU)
python scripts/vast_manager.py --episode episodes/doc01_deep_ocean_template.json --stage keyframes --run

# -> Inspect & approve outputs/doc01_deep_ocean_template/keyframes/*.png locally ($0)!

# Stage B: Render Wan2.2 hero motion shots only (kenburns & stock skip GPU, auto-destroys GPU)
python scripts/vast_manager.py --episode episodes/doc01_deep_ocean_template.json --stage animate --run
```

### 4. Master Final YouTube MP4 Locally (`$0`)
```powershell
python scripts/assemble_video.py `
  --episode episodes/doc01_deep_ocean_template.json `
  --clips-dir outputs/doc01_deep_ocean_template `
  --ambient assets/ocean_ambient.wav `
  --bgm assets/cinematic_doc_bgm.mp3 `
  --out outputs/doc01_final.mp4
```

## Safety & YouTube Checklist
- Confirm zero active instances after every run: `vastai show instances`.
- Enable YouTube Studio's **Altered or Synthetic Content** disclosure when uploading.
