# Panduan Setup OAuth 2.0 YouTube Studio MCP (`$0`, Read-Only, ~5 Menit)

Server MCP `youtube-studio` memakai **API resmi Google** dengan izin **READ-ONLY** (`youtube.readonly` & `yt-analytics.readonly`), jadi tidak bisa mengubah, mengedit, atau menghapus video channel Anda.

---

## Langkah 1: Buat Project Gratis di Google Cloud Console
1. Buka [https://console.cloud.google.com/](https://console.cloud.google.com/) dan login dengan akun Google channel YouTube Anda (tidak perlu kartu kredit).
2. Klik dropdown project di kiri atas → **New Project** → beri nama misalnya `uncharted-time-analytics` → klik **Create**.
3. Pastikan project tersebut sudah terpilih.

## Langkah 2: Aktifkan 2 API Resmi YouTube
Di menu kiri buka **APIs & Services → Library**, lalu cari dan klik **Enable** pada keduanya:
1. **YouTube Data API v3**
2. **YouTube Analytics API**

## Langkah 3: Konfigurasi OAuth Consent Screen (Mode Testing — Tanpa Verifikasi Google)
1. Buka **Google Auth Platform** (atau **APIs & Services → OAuth consent screen**).
2. Pilih **External** → isi App name (mis. `Uncharted Time MCP`), User support email & Developer email (email Google Anda) → **Save**.
3. Di menu **Audience / Test users**, klik **+ Add users** → masukkan **email Google pemilik channel YouTube Anda** → **Save**.
   *(Biarkan status tetap **Testing** — tidak perlu submit verifikasi ke Google!)*

## Langkah 4: Buat Desktop OAuth Client ID & Download JSON
1. Buka **Clients** (atau **APIs & Services → Credentials → + Create Credentials → OAuth client ID**).
2. Application type: pilih **Desktop app** → beri nama `Antigravity Local MCP` → klik **Create**.
3. Klik **Download JSON**.
4. Simpan file JSON tersebut (tidak perlu rename, atau rename jadi `client_secret.json`) ke folder:
   ```
   D:\Regi\test-anim\blender-3d-animation-video\ai-video-pipeline\.secrets\youtube_oauth\
   ```
   *(Folder `.secrets/` sudah masuk `.gitignore` sehingga tidak akan pernah ter-commit ke Git.)*

## Langkah 5: Login OAuth Sekali via Terminal
Jalankan perintah ini di PowerShell:
```powershell
python D:\Regi\test-anim\blender-3d-animation-video\ai-video-pipeline\mcp_servers\youtube_studio\auth.py
```
1. Browser akan terbuka otomatis → pilih akun Google channel **Uncharted Time**.
2. Jika muncul layar *"Google hasn't verified this app"* (normal untuk app personal mode Testing), klik **Continue** → setujui izin **View your YouTube account & View YouTube Analytics reports**.
3. Terminal akan menampilkan nama channel Anda dan menyimpan `token.json` secara lokal.
4. **Restart / buka sesi baru Antigravity** agar MCP `youtube-studio` langsung aktif di daftar tools.

> **Catatan:** Pada mode OAuth *Testing* Google, refresh token kadaluarsa setiap 7 hari. Jika muncul `AUTH_NOT_READY`, cukup jalankan ulang `auth.py` (~5 detik).
