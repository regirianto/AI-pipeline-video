#!/usr/bin/env bash
# Vast.ai On-Start Bootstrap Script (v2.7 — Ultra-Fast `uv` + Real API Watchdog)
set -euo pipefail

mkdir -p /workspace
exec > >(tee -a /workspace/onstart.log) 2>&1
trap 'rc=$?; if [ "$rc" -ne 0 ]; then echo "EXIT=$rc" > /workspace/ONSTART_FAILED; fi' EXIT

export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
if [ -n "${HF_TOKEN:-}" ]; then
  export HF_TOKEN
fi
export DEBIAN_FRONTEND=noninteractive
HARD_TIMEOUT_MIN="${HARD_TIMEOUT_MIN:-90}"
REQUIRED_MODES="${REQUIRED_MODES:-t2v,i2v,s2v,keyframe}"
VAST_API_KEY="${VAST_API_KEY:-}"
RAW_ID="${VAST_INSTANCE_ID:-${VAST_CONTAINERLABEL:-}}"
INSTANCE_NUM="${RAW_ID#C.}"

echo "[onstart] Arming REAL Vast.ai API self-destroy watchdog: ${HARD_TIMEOUT_MIN}m (instance=${INSTANCE_NUM:-unknown})"
(
  sleep $((HARD_TIMEOUT_MIN * 60))
  echo "[watchdog] Hard timeout (${HARD_TIMEOUT_MIN}m) reached! Destroying Vast.ai instance..."
  pkill -f "main.py" || true
  if [ -n "$VAST_API_KEY" ] && [ -n "$INSTANCE_NUM" ]; then
    curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/${INSTANCE_NUM}/" \
      -H "Authorization: Bearer ${VAST_API_KEY}" \
      -H "Accept: application/json" || true
  fi
) &

has_mode() {
  echo ",${REQUIRED_MODES}," | grep -q ",$1,"
}

echo "[onstart] Running 8-second real HuggingFace download speed check..."
HF_BPS="$(curl -L -s --max-time 8 -r 0-52428800 -o /dev/null -w '%{speed_download}' https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors 2>/dev/null | cut -d. -f1 || echo 0)"
HF_MBPS=$(( ${HF_BPS:-0} / 1048576 ))
MIN_MBPS="${MIN_REAL_DOWNLOAD_MBPS:-25}"
echo "[onstart] Measured real HuggingFace download speed: ${HF_MBPS} MB/s (min required: ${MIN_MBPS} MB/s)"
if [ "${HF_MBPS}" -lt "${MIN_MBPS}" ]; then
  echo "[onstart] FAIL-FAST: Host download too slow (${HF_MBPS} MB/s < ${MIN_MBPS} MB/s)! Self-destroying to save cost..."
  echo "${HF_MBPS}" > /workspace/SLOW_HOST
  if [ -n "$VAST_API_KEY" ] && [ -n "$INSTANCE_NUM" ]; then
    curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/${INSTANCE_NUM}/" \
      -H "Authorization: Bearer ${VAST_API_KEY}" \
      -H "Accept: application/json" || true
  fi
  exit 1
fi

echo "[onstart] Installing uv + Python tools (REQUIRED_MODES=${REQUIRED_MODES})..."
if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends git curl >/dev/null
fi

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ -x "/venv/main/bin/python" ]; then
  export PATH="/venv/main/bin:$PATH"
fi
PY_BIN="$(which python3)"
echo "[onstart] Using uv=$(which uv) python=${PY_BIN} ($("${PY_BIN}" -c 'import torch; print("torch="+torch.__version__)' 2>/dev/null || echo 'no-torch'))"

uv pip install --python "$PY_BIN" --no-progress huggingface_hub hf_transfer requests pyyaml soundfile imageio-ffmpeg

hf_dl() {
  if command -v hf >/dev/null 2>&1; then
    hf download "$@"
  else
    huggingface-cli download "$@"
  fi
}

COMFYUI_COMMIT="237920d"
VHS_COMMIT="775ae69"
WAN_COMMIT="a7439db"
MMAUDIO_COMMIT="8eaeb72"
RIFE_COMMIT="1dc610d"

pin_repo() {
  local dir="$1"
  local commit="$2"
  if [ -n "$commit" ]; then
    (cd "$dir" && git fetch --depth 1 origin "$commit" >/dev/null 2>&1 && git checkout -q FETCH_HEAD) || true
  fi
}

cd /workspace
if [ ! -d "/workspace/ComfyUI" ]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
  pin_repo /workspace/ComfyUI "$COMFYUI_COMMIT"
fi
cd /workspace/ComfyUI
grep -vE '^(torch|torchvision|torchaudio)([<>=!~ ]|$)' requirements.txt > /tmp/comfy_req.txt
uv pip install --python "$PY_BIN" --no-progress -r /tmp/comfy_req.txt

mkdir -p custom_nodes
cd custom_nodes

install_node() {
  local repo="$1"
  local dir="$2"
  local commit="${3:-}"
  if [ ! -d "$dir" ]; then
    git clone --depth 1 "$repo" "$dir"
    pin_repo "$dir" "$commit"
  fi
  if [ -f "$dir/requirements.txt" ]; then
    grep -vE '^(torch|torchvision|torchaudio)([<>=!~ ]|$)' "$dir/requirements.txt" > /tmp/node_req.txt || true
    uv pip install --python "$PY_BIN" --no-progress -r /tmp/node_req.txt || true
  fi
}

install_node "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git" "ComfyUI-VideoHelperSuite" "$VHS_COMMIT"

if has_mode "t2v" || has_mode "i2v" || has_mode "s2v"; then
  install_node "https://github.com/kijai/ComfyUI-WanVideoWrapper.git" "ComfyUI-WanVideoWrapper" "$WAN_COMMIT"
fi

if has_mode "ltx25_av"; then
  install_node "https://github.com/Lightricks/ComfyUI-LTXVideo.git" "ComfyUI-LTXVideo"
fi

if has_mode "sfx"; then
  install_node "https://github.com/kijai/ComfyUI-MMAudio.git" "ComfyUI-MMAudio" "$MMAUDIO_COMMIT"
fi

if has_mode "rife"; then
  install_node "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git" "ComfyUI-Frame-Interpolation" "$RIFE_COMMIT"
  if [ -f "ComfyUI-Frame-Interpolation/requirements-no-cupy.txt" ]; then
    grep -vE '^(torch|torchvision|torchaudio|opencv-python|opencv-contrib-python)([<>=!~ ]|$)' \
      "ComfyUI-Frame-Interpolation/requirements-no-cupy.txt" > /tmp/rife_req.txt || true
    uv pip install --python "$PY_BIN" --no-progress -r /tmp/rife_req.txt || true
  fi
fi

# Ensure headless OpenCV after all custom_nodes so VideoHelperSuite imports cleanly without libGL.so.1!
uv pip uninstall --python "$PY_BIN" opencv-python opencv-contrib-python >/dev/null 2>&1 || true
uv pip install --python "$PY_BIN" --no-progress opencv-python-headless

if has_mode "i2v_14b" || has_mode "t2v" || has_mode "i2v" || has_mode "s2v"; then
  echo "[onstart] Installing SageAttention for 2x+ lossless Wan 2.2 speedup..."
  uv pip install --python "$PY_BIN" --no-progress sageattention || true
fi

cd /workspace/ComfyUI
mkdir -p models/diffusion_models models/text_encoders models/vae models/loras models/checkpoints models/audio_encoders models/mmaudio input

if has_mode "t2v" || has_mode "i2v" || has_mode "s2v"; then
  echo "[onstart] Downloading Wan2.2 shared text encoder (UMT5-XXL FP8) & Wan2.2 VAE..."
  hf_dl Comfy-Org/Wan_2.2_ComfyUI_Repackaged \
    split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
    split_files/vae/wan2.2_vae.safetensors \
    --local-dir models
fi

if has_mode "t2v" || has_mode "i2v"; then
  echo "[onstart] Downloading Wan2.2-TI2V-5B (Apache 2.0)..."
  hf_dl Comfy-Org/Wan_2.2_ComfyUI_Repackaged \
    split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors \
    --local-dir models
fi

if has_mode "i2v_14b"; then
  echo "[onstart] Downloading Wan2.2-I2V-14B FP8 (High+Low MoE) + LightX2V 4-Step LoRAs + Wan2.1 VAE + UMT5-XXL..."
  hf_dl Comfy-Org/Wan_2.2_ComfyUI_Repackaged \
    split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors \
    split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors \
    split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors \
    split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors \
    split_files/vae/wan_2.1_vae.safetensors \
    split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
    --local-dir models
fi

if has_mode "s2v"; then
  echo "[onstart] Downloading Wan2.2-S2V-14B FP8 (Apache 2.0) + Wav2Vec2 audio encoder..."
  hf_dl Comfy-Org/Wan_2.2_ComfyUI_Repackaged \
    split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors \
    split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors \
    --local-dir models
fi

if has_mode "ltx25_av"; then
  echo "[onstart] Downloading LTX-2.5 FP8 checkpoint..."
  hf_dl Lightricks/LTX-Video \
    --include "*fp8*.safetensors" \
    --local-dir models/checkpoints
fi

if has_mode "keyframe"; then
  echo "[onstart] Downloading FLUX.1-schnell FP8 (Apache 2.0)..."
  hf_dl Comfy-Org/flux1-schnell \
    flux1-schnell-fp8.safetensors \
    --local-dir models/checkpoints
fi

if has_mode "keyframe_zimage"; then
  echo "[onstart] Downloading Z-Image-Turbo BF16 + Qwen3-4B + AE VAE (Apache 2.0)..."
  hf_dl Comfy-Org/z_image_turbo \
    split_files/diffusion_models/z_image_turbo_bf16.safetensors \
    split_files/text_encoders/qwen_3_4b.safetensors \
    split_files/vae/ae.safetensors \
    --local-dir models
fi

if has_mode "keyframe_qwen_edit"; then
  echo "[onstart] Downloading Qwen-Image-Edit 2511 FP8 + Qwen2.5-VL + VAE + Lightning 8-step LoRA (Apache 2.0)..."
  hf_dl Comfy-Org/Qwen-Image-Edit_ComfyUI \
    split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors \
    --local-dir models
  hf_dl Comfy-Org/Qwen-Image_ComfyUI \
    split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors \
    split_files/vae/qwen_image_vae.safetensors \
    --local-dir models
  hf_dl lightx2v/Qwen-Image-Edit-2511-Lightning \
    Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors \
    --local-dir models/loras
fi

if has_mode "sfx"; then
  echo "[onstart] Downloading MMAudio Large 44k v2 (MIT, Video-to-Audio Foley)..."
  hf_dl Kijai/MMAudio_safetensors \
    mmaudio_large_44k_v2_fp16.safetensors \
    mmaudio_vae_44k_fp16.safetensors \
    mmaudio_synchformer_fp16.safetensors \
    apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors \
    --local-dir models/mmaudio
fi

for sub in diffusion_models text_encoders vae loras checkpoints audio_encoders; do
  if [ -d "models/split_files/$sub" ]; then
    mv -f models/split_files/$sub/* "models/$sub/" 2>/dev/null || true
  fi
done

VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]' || echo 0)"
if [ "${VRAM_MB:-0}" -ge 40000 ]; then
  VRAM_FLAGS=""
elif [ "${VRAM_MB:-0}" -ge 30000 ]; then
  VRAM_FLAGS="--reserve-vram 3.0"
else
  VRAM_FLAGS="--lowvram --reserve-vram 5.0"
fi
SPEED_FLAGS="--fast fp8_matrix_mult"
if "$PY_BIN" -c "import sageattention" >/dev/null 2>&1; then
  SPEED_FLAGS="--use-sage-attention --fast fp8_matrix_mult"
fi
echo "[onstart] Starting ComfyUI headless server on 0.0.0.0:8188 (VRAM=${VRAM_MB}MB flags='${VRAM_FLAGS} ${SPEED_FLAGS}')..."
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
nohup python3 main.py --listen 0.0.0.0 --port 8188 ${VRAM_FLAGS} ${SPEED_FLAGS} --preview-method none </dev/null >/workspace/comfyui.log 2>&1 &

for i in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
    touch /workspace/READY
    echo "[onstart] ComfyUI READY!"
    exit 0
  fi
  sleep 2
done

echo "[onstart] ERROR: ComfyUI did not respond within 180s. Check /workspace/comfyui.log"
exit 1
