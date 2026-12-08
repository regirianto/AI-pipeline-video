# PRD: Ephemeral Open-Source 3D Animation Video Pipeline (Vast.ai)

**Status:** Implemented & Hardened (v2.6 — Dual-Format Cartoon + Documentary + 4-Layer SFX Engine)  
**Versi:** 2.6 (Unified Pipeline: Shots + Segments + Ken Burns + Frame-Synced MMAudio SFX + Broadcast Mastering)  
**Target Kualitas:** Video 3D / Sinematik (`720p–1080p`, `24 fps`) — bebas gaya lewat `style_prefix` (Pixar/Disney 3D, BBC/IMAX Documentary, Sci-Fi, History, dll)  
**Bahasa Audio:** **English** — Local CPU TTS `$0` (`Kokoro-82M` / `Edge-TTS` + kontrol `speed`) atau rekaman suara manusia (`audio_ref`)  
**Mode Input:** Hybrid — **`t2v`**, **`i2v`**, **`s2v`** (lip-sync), **`ltx25_av`**, plus **`kenburns`** (Flux + FFmpeg zoom/pan `$0` GPU video) & **`stock`** (`video_ref` `$0` GPU)  
**Strategi Biaya:** Ephemeral GPU on-demand di **Vast.ai** (`$0` saat idle, budget total awal `< $30`)  
**Local Tools Terverifikasi:** `ffmpeg.exe`, `ffprobe.exe`, `python.exe`, `uv.exe` tersedia di mesin lokal.

---

## 1. Executive Summary & Product Vision

Membangun sistem produksi video animasi 3D semi-otomatis untuk channel YouTube yang mampu menghasilkan kualitas visual setara film pendek **Pixar / Disney / Kling AI** tanpa modeling/rigging 3D manual dan tanpa biaya langganan API video mahal (`$30–$40`/video di Kling 4.0).

Prinsip inti arsitektur v2.0:
1. **Zero Idle Cost & Bulletproof Billing Guard:** GPU Vast.ai hanya disewa saat batch generate berjalan, lalu dihancurkan melalui **dual kill-switch**: `try...finally: vastai destroy instance` di lokal **+** background watchdog di dalam container yang memanggil **Vast.ai DELETE REST API secara langsung** (`curl -X DELETE https://console.vast.ai/api/v0/instances/${INSTANCE_NUM}/`) — bukan `shutdown -h` yang tidak bekerja di Docker container.
2. **Offline-First Staging (`$0`):** Penulisan cerita, generasi audio dialog English (`scripts/generate_audio.py` via Kokoro-82M / Edge-TTS), pengukuran durasi eksak (`ffprobe`), kalkulasi frame dinamis (`4k+1` Wan / `8k+1` LTX), review keyframe, dan penggabungan FFmpeg + continuous ambient bed dilakukan **100% di laptop lokal (`$0`)**.
3. **100% Open-Source & Aman Komersial:** Model inti berlisensi **Apache 2.0** (`Wan2.2-TI2V-5B`, `Wan2.2-S2V-14B`, `FLUX.1-schnell`, `Kokoro-82M`) bebas royalti dan aman untuk monetisasi YouTube global.
4. **Fail-Fast & Crash-Resilient:** Preflight `GET /object_info` memverifikasi semua node & bobot model sebelum antrean GPU dimulai; setiap shot langsung diunduh begitu selesai dan dicatat ke `manifest.json` lokal sehingga resume 100% idempoten jika SSH putus.

---

## 2. Strategi Channel, COPPA & Kebijakan YouTube

| Target Channel | Durasi Ideal | Estimasi RPM | Peran & Syarat Penting |
| :--- | :--- | :--- | :--- |
| **YouTube Dokumenter / Explainer (English)** | `3–5 menit` (pilot) → `8–15 menit` (mid-roll) | **`$3.00 – $10.00+`** | **RPM tertinggi & 0% risiko *Made for Kids*.** Cocok memakai format `segments` (narasi kontinu + hybrid `kenburns`/`stock`/`t2v`). |
| **YouTube Biasa (All-Ages / Family Pixar Short)** | `3–5 menit` (awal) → `8–10 menit` (mid-roll) | **`$1.00 – $4.00+`** | Cocok untuk kartun/serial karakter (format `shots` + `s2v` lip-sync). Hindari tema balita/preschool! |
| **YouTube Shorts** | `30–50 detik` | `$0.01 – $0.07` | **Funnel akuisisi subscriber & tes konsep** (diambil dari potongan episode utama). |
| **YouTube Kids (*Made for Kids*)** | `3–5 menit` → kompilasi `15–30 menit` | `$0.05 – $0.50` | Hindari jika mengejar RPM tinggi. |

> [!WARNING]
> **Anti Auto-Label *Made for Kids* (COPPA Risk):**
> Sistem klasifikasi otomatis YouTube sangat agresif menandai animasi bertema balita/edukasi anak (preschool/counting) sebagai **Made for Kids** walaupun kreator tidak mencentangnya—langsung memotong RPM ke `$0.05–$0.50` dan mematikan kolom komentar.
> - **Aturan Cerita v2.0 (Story-Agnostic):** Pipeline ini 100% bebas genre & cerita (komedi, petualangan, sci-fi, fantasi, fabel, misteri, slice-of-life, dll). Jika targetnya RPM tinggi, pastikan premis, konflik, dan humor menyasar audiens umum/keluarga (*All-Ages / General Audience* ala film pendek Pixar), bukan tema preschool.
> - **Mandatory YouTube Disclosure:** Wajib mencentang label **Altered or Synthetic Content** di YouTube Studio (`"altered_synthetic_disclosure": true`) pada setiap upload agar akun aman dari demonetisasi.

---

## 3. Product Requirements

### 3.1 Functional Requirements (FR)

| ID | Kebutuhan | Spesifikasi v2.0 |
| :--- | :--- | :--- |
| **FR-01** | **Dual-Format Storyboard (`shots` & `segments`)** | Mendukung 2 format dalam 1 pipeline: **`shots`** (kartun/serial berbasis adegan) dan **`segments`** (dokumenter dengan 1 track narasi kontinu 10–30 detik melintasi multi-klip B-roll `≤ 5s`). |
| **FR-02** | **Local `$0` TTS, `audio_ref` & Safe Frame Cap** | `scripts/generate_audio.py` mendukung TTS lokal (`Kokoro-82M` / `Edge-TTS` + `speed`) maupun rekaman suara manusia (`audio_ref`), mengukur durasi via `ffprobe`, membagi durasi segmen ke `visuals`, dan membatasi `t2v`/`i2v` Wan 2.2 pada `MAX_WAN_FRAMES = 121` (`5.04s`) agar bebas OOM & temporal drift. |
| **FR-03** | **Two-Stage Keyframes + Hybrid `$0` Visuals (`kenburns` & `stock`)** | Mendukung `--stage keyframes` → inspeksi manual → `--stage animate`, plus mode **`kenburns`** (gambar Flux/user dianimasikan zoom/pan halus via FFmpeg lokal `$0` GPU) dan **`stock`** (`video_ref` footage arsip/lokal `$0` GPU). Jika seluruh stage lokal, `vast_manager.py` otomatis skip sewa GPU (`$0.00`). |
| **FR-04** | **Single-Engine Visual Consistency** | Pilot mengunci **1 engine utama per episode** (`wan22`: `t2v` + `i2v` + `s2v`) untuk menghindari lompatan warna/lighting. Pencampuran `ltx25_av` + `wan22` dalam 1 episode diblokir otomatis kecuali user memaksa `--allow-mixed-engines`. |
| **FR-05** | **ComfyUI Preflight Validator** | `run_episode.py` memanggil `GET /object_info` sebelum antrean pertama untuk memverifikasi semua `class_type`, required inputs, dan ketersediaan file model (`unet_name`, `clip_name`, `vae_name`, `ckpt_name`, `audio_encoder_name`). Fail-fast dalam < 2 detik jika ada mismatch. |
| **FR-06** | **Incremental Download & Idempotent Resume** | Setiap klip `.mp4`/`.png` langsung diunduh segera setelah selesai dan dicatat (beserta SHA-256 hash parameter) ke `outputs/<episode_id>/manifest.json` secara atomik. Jika koneksi/host putus di shot ke-35/47, run ulang otomatis melompati 34 shot yang sudah selesai. |
| **FR-07** | **4-Layer Audio Mastering (Narration + SFX + Ambient + BGM)** | `scripts/assemble_video.py` menggabungkan 4 layer audio: **Narration** + **Per-Visual SFX/Foley** (frame-synced `MMAudio` via `sfx_prompt` + manual `sfx_ref`/`sfx_events` dengan auto `atempo` video-stretch sync & gentle ducking) + **Ambient Bed** + **Ducked BGM** (`sidechaincompress`) + **`loudnorm -14 LUFS`** + chunked `.srt` (`≤ 9` kata/cue). |
| **FR-08** | **Ephemeral Vast.ai Orchestrator** | `scripts/vast_manager.py` mencari GPU termurah dengan filter ketat (`disk_space>=120`, `inet_down>=500`, `inet_down_cost<=0.005`, `inet_up_cost<=0.01`, `reliability>=0.98`), mengirim `REQUIRED_MODES` untuk lazy download, membuka SSH tunnel, menjalankan stage, dan **wajib `destroy_instance()` di blok `finally`**. |

### 3.2 Non-Functional Requirements (NFR)

- **NFR-01 (Dual Billing Kill-Switch):** `vast_manager.py` `finally: destroy_instance()` **+** Vast.ai DELETE API watchdog di `vastai_onstart.sh` (`HARD_TIMEOUT_MIN=90`, memanggil `DELETE /api/v0/instances/${INSTANCE_NUM}/` dengan `VAST_API_KEY`).
- **NFR-02 (Bandwidth & Disk Safety):** `min_disk_gb: 120`, `max_inet_down_cost: 0.005` (`$/GB`), `max_inet_up_cost: 0.01`, serta lazy download (`REQUIRED_MODES`) agar tidak pernah kena biaya bandwidth tersembunyi `$2–$3` atau disk penuh.
- **NFR-03 (Workflow Integrity):** Tidak memasang LoRA yang tidak kompatibel antar arsitektur (contoh bug v1.1: `A14B` Lightning LoRA yang sempat ditempel ke `TI2V-5B` sudah dihapus; `wf_t2v_wan22.json` & `wf_i2v_wan22.json` memakai sampler native `TI2V-5B` yang valid, dan `wf_s2v_talking.json` memakai `LoadAudio` + `AudioEncoderLoader` (`wav2vec2_large_english_fp16.safetensors`) + `AudioEncoderEncode`).

---

## 4. Rekomendasi Model Open-Source (Core AI Stack v2.0)

| Fungsi | Model Utama | Lokasi Eksekusi | File Bobot di ComfyUI | Lisensi |
| :--- | :--- | :--- | :--- | :--- |
| **English TTS (Dialog)** | **`Kokoro-82M`** / **`Edge-TTS`** | **Laptop Lokal (`$0`)** | Local `.wav` (24kHz mono) | **Apache 2.0** |
| **T2V & I2V Utama** | **`Wan2.2-TI2V-5B`** (FP8 compute) | Vast.ai GPU (lazy) | `wan2.2_ti2v_5B_fp16.safetensors` | **Apache 2.0** |
| **Lip-Sync Talking (S2V)** | **`Wan2.2-S2V-14B`** (FP8) + **Wav2Vec2** | Vast.ai GPU (lazy) | `wan2.2_s2v_14B_fp8_scaled.safetensors` + `wav2vec2_large_english_fp16.safetensors` | **Apache 2.0** |
| **Shared Encoders (Wan)** | **UMT5-XXL FP8** + **Wan2.2 VAE** | Vast.ai GPU (lazy) | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` + `wan2.2_vae.safetensors` | **Apache 2.0** |
| **Keyframe Generator** | **`FLUX.1-schnell` FP8** | Vast.ai GPU (lazy) | `flux1-schnell-fp8.safetensors` | **Apache 2.0** |
| **Frame-Synced SFX / Foley** | **`MMAudio Large 44k v2`** *(opsional via `sfx_prompt`)* | Vast.ai GPU (lazy) | `mmaudio_large_44k_v2_fp16.safetensors` + Synchformer | **MIT** |
| **Alternatif 1-Pass AV** | **`LTX-2.5` FP8** *(episode terpisah)* | Vast.ai GPU (lazy) | `ltx-2.5-fp8.safetensors` | Commercial < $10M rev |

> [!NOTE]
> **Aturan Single-Engine Consistency:** Untuk setiap episode, kunci **`"engine": "wan22"`** (gabungan `t2v` + `i2v` + `s2v` dengan warna & lighting seragam, plus `ambient_bed_path` di FFmpeg) **ATAU** **`"engine": "ltx25"`** (seluruh shot `ltx25_av`). Jangan mencampur keduanya dalam satu episode agar tidak terjadi lompatan visual maupun *dead air*.

---

## 5. Rekomendasi GPU Vast.ai & Filter Sewa Wajib

| Tier GPU Vast.ai | VRAM | Harga Pasar | Rekomendasi Penggunaan |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Rekomendasi):** **RTX 5090** | **32 GB GDDR7** | `~$0.55 – $0.75 / jam` | Terbaik untuk batch episode 3–8 menit (muat `Wan2.2-S2V-14B FP8` + `TI2V-5B` dengan minim offload). |
| **Tier 2 (Budget):** **RTX 4090** | **24 GB GDDR6X** | `~$0.30 – $0.42 / jam` | Ideal untuk `--stage keyframes` (Flux cepat!) dan pilot/Shorts (`--lowvram` aktif). |

### Filter Wajib Vast.ai (`config.yaml` & `vast_manager.py`)
- `disk_space >= 120` (mencegah disk penuh saat memuat ComfyUI + encoders + weights + cache).
- `inet_down >= 500` Mbps (download lazy ~20–45 GB selesai dalam 4–10 menit via `hf_transfer`).
- `inet_down_cost <= 0.005` & `inet_up_cost <= 0.01` (`$/GB`, memblokir host yang menagih bandwidth mahal).
- `reliability >= 0.98`, `cuda_vers >= 12.4`, `rentable=true` (On-Demand, bukan Interruptible).

```bash
vastai search offers "gpu_name=RTX_5090 num_gpus=1 inet_down>=500 inet_down_cost<=0.005 inet_up_cost<=0.01 disk_space>=120 reliability>=0.98 cuda_vers>=12.4 rentable=true" -o "dph+"
```

---

## 6. Estimasi Biaya Rinci & Perbandingan Kling AI

| Skenario Produksi (RTX 5090 `$0.65/j` / RTX 4090 `$0.35/j`) | Total Waktu GPU (incl. lazy setup) | Estimasi Biaya | Rupiah (~Rp16rb/$) |
| :--- | :--- | :--- | :--- |
| **Stage Keyframes Pilot (2–4 keyframe Flux)** | ~8 menit | **`~$0.05 – $0.09`** | **~Rp1.000 – Rp1.500** |
| **Pilot Video 16–20 Detik (4 shot Wan 2.2)** | ~15–20 menit | **`~$0.15 – $0.22`** | **~Rp2.500 – Rp3.500** |
| **1 YouTube Short (45 detik, ~12 klip)** | ~25–35 menit | **`~$0.25 – $0.38`** | **~Rp4.000 – Rp6.000** |
| **Dokumenter Hybrid 3 Menit (50% Ken Burns + 50% Wan2.2)** | ~25 menit | **`~$0.30 – $0.45`** | **~Rp5.000 – Rp7.500** *(hemat 60%, skip S2V 14B!)* |
| **Dokumenter Hybrid 8 Menit (Mid-Roll)** | ~55–75 menit | **`~$0.55 – $0.95`** | **~Rp9.000 – Rp15.000** |
| **1 Episode Kartun Long-Form (3 menit, ~47 klip)** | ~75–105 menit | **`~$0.80 – $1.20`** | **~Rp13.000 – Rp19.000** |
| **Kling AI Pro (pembanding 10 video × 3 menit)** | Langganan kredit hangus | **`~$330 – $400`** | **~Rp5,5 jt** *(PRD hemat ~96%)* |

---

## 7. Arsitektur Sistem v2.0

### 7.1 Diagram Alur Eksekusi (Two-Stage, Fail-Fast, Crash-Resilient)

```mermaid
flowchart TD
    L1["[Lokal $0] 1. Tulis episodes/<episode_id>.json (bebas genre/karakter, single-engine)"] --> L2["[Lokal $0] 2. scripts/generate_audio.py -> WAV lokal + ffprobe -> frame 4k+1"]
    L2 --> V1["[Vast.ai] 3. vast_manager.py --stage keyframes (lazy download Flux saja)"]
    V1 --> L3["[Lokal $0] 4. Inspeksi & Approve keyframes/ + Auto-Destroy GPU"]
    L3 --> V2["[Vast.ai] 5. vast_manager.py --stage animate (lazy download Wan2.2 + API Watchdog)"]
    V2 --> P1["[Preflight] 6. GET /object_info verifikasi semua node & bobot model"]
    P1 --> R1["[Loop per Shot] 7. Upload keyframe & WAV -> Render -> Download langsung -> Update manifest.json"]
    R1 --> V3["[Vast.ai] 8. finally: vastai destroy instance (Verified $0 billing)"]
    V3 --> L4["[Lokal $0] 9. assemble_video.py -> Mix ambient_bed + BGM + ffprobe .srt -> final.mp4"]
```

### 7.2 Struktur Folder Proyek (`ai-video-pipeline/`)

```text
ai-video-pipeline/
├── PRD.md                             # Spesifikasi produk & arsitektur v2.0 (dokumen ini)
├── README.md                          # Panduan setup & alur 4 langkah harian
├── config.yaml                        # GPU, disk>=120GB, inet_cost<=0.005, timeout, audio defaults
├── requirements.txt                   # Dependensi CLI + opsi TTS lokal (kokoro / edge-tts)
├── scripts/
│   ├── generate_audio.py              # Local ($0) English TTS + ffprobe dynamic 4k+1/8k+1 frames
│   ├── vastai_onstart.sh              # Lazy model download + Vast.ai REST API self-destroy watchdog
│   ├── vast_manager.py                # Ephemeral GPU orchestrator + bandwidth filters + finally destroy
│   ├── run_episode.py                 # Preflight /object_info + --stage + incremental manifest.json resume
│   └── assemble_video.py              # Local FFmpeg: concat + ambient_bed + BGM + ffprobe-timed .srt
├── workflows/
│   ├── wf_t2v_wan22.json              # Wan2.2-TI2V-5B native Text-to-Video
│   ├── wf_i2v_wan22.json              # Wan2.2-TI2V-5B native Image-to-Video
│   ├── wf_s2v_talking.json            # LoadAudio + Wav2Vec2 + Wan2.2-S2V-14B Lip-Sync
│   ├── wf_ltx25_av.json               # Optional single-engine LTX-2.5 FP8 Joint AV
│   └── wf_keyframe_flux.json          # FLUX.1-schnell FP8 Keyframe generator
├── episodes/
│   └── <episode_id>.json              # Storyboard JSON per episode (bebas genre, karakter, & gaya visual)
├── concepts/                          # Simpan character reference sheets (<character_id>_ref.png)
└── outputs/                           # audio/, keyframes/, *.mp4, manifest.json, audio_manifest.json
```

### 7.3 Skema Umum `episodes/<episode_id>.json` (Story-Agnostic)

Setiap episode cukup mendefinisikan gaya visual, referensi karakter, audio latar, dan daftar shot tanpa mengubah kode pipeline:

```json
{
  "episode_id": "<episode_id>",
  "title": "<Episode Title>",
  "language": "en",
  "engine": "wan22",
  "audience_tier": "all_ages_family",
  "altered_synthetic_disclosure": true,
  "style_prefix": "<gaya visual global, mis. Pixar 3D animated film / stylized sci-fi / cinematic lighting>",
  "negative_prompt": "blurry, deformed hands, extra fingers, distorted face, low quality, watermark, text",
  "resolution": [1280, 720],
  "fps": 24,
  "ambient_bed_path": "assets/<ambient_bed>.wav",
  "ambient_volume": 0.12,
  "bgm_path": "assets/<bgm>.mp3",
  "bgm_volume": 0.14,
  "character_refs": {
    "char_a": "concepts/char_a_ref.png",
    "char_b": "concepts/char_b_ref.png"
  },
  "shots": [
    {
      "id": "shot_01_establishing",
      "mode": "t2v",
      "duration_sec": 4,
      "seed": 1001,
      "prompt": "<deskripsi lingkungan & pergerakan kamera>"
    },
    {
      "id": "shot_02_dialogue",
      "mode": "s2v",
      "seed": 1002,
      "character_ref": "char_a",
      "image_ref": "",
      "generate_keyframe_prompt": "<deskripsi pose/komposisi keyframe karakter A>",
      "voice": "am_michael",
      "dialogue": "<dialog bahasa Inggris — durasi & frame dihitung otomatis via ffprobe>",
      "prompt": "<ekspresi & gestur saat berbicara>"
    },
    {
      "id": "shot_03_action",
      "mode": "i2v",
      "duration_sec": 4,
      "seed": 1003,
      "character_ref": "char_b",
      "image_ref": "",
      "generate_keyframe_prompt": "<deskripsi keyframe karakter B>",
      "prompt": "<aksi visual / reaksi karakter>"
    }
  ]
}
```

---

## 8. Risks & Mitigations (v2.0 Audit Complete)

| Risiko | Mitigasi Terimplementasi (v2.0) |
| :--- | :--- |
| **`shutdown -h` tidak matikan billing Docker Vast.ai** | Diganti background watchdog **Vast.ai REST API `DELETE /api/v0/instances/${ID}/`** di `vastai_onstart.sh` + `finally: destroy_instance()` di `vast_manager.py`. |
| **Disk penuh / biaya download bandwidth tersembunyi** | Filter ketat `disk_space>=120`, `inet_down>=500`, `inet_down_cost<=0.005`, `inet_up_cost<=0.01` + lazy download `REQUIRED_MODES`. |
| **Error 400 ComfyUI saat GPU sedang billing** | Preflight `GET /object_info` di `run_episode.py` memvalidasi `class_type`, input wajib, & file model sebelum antrean pertama; LoRA mismatch `A14B` di `TI2V-5B` dihapus. |
| **SSH putus / host crash di tengah batch** | Download langsung per-shot + simpan state atomik ke `manifest.json`; run ulang otomatis melewati shot yang sudah selesai. |
| **Kalimat dialog terpotong oleh `duration_sec` statis** | TTS lokal (`generate_audio.py`) mengukur durasi `.wav` via `ffprobe` + padding `0.40s` dan menghitung frame eksak `4k+1` / `8k+1`. |
| **Keyframe cacat terlanjur dianimasikan** | Dipisah menjadi `--stage keyframes` (review manual) lalu `--stage animate` + dukungan `character_ref`. |
| **Lompatan visual & *dead air* antar-shot** | Single-engine lock (`"engine": "wan22"`) + continuous `ambient_bed_path` mix di `assemble_video.py`. |
| **Auto-label YouTube *Made for Kids* (RPM jatuh)** | Aturan penulisan cerita diarahkan ke *All-Ages / General Audience* (bebas genre non-preschool) + flag `altered_synthetic_disclosure: true`. |
