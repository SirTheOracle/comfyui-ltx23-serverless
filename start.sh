#!/bin/bash
set -e
echo "=========================================="
echo "Starting ComfyUI LTX-2.3 Video Worker"
echo "=========================================="

download_file() {
    local url=$1
    local dest=$2

    if [ -f "$dest" ]; then
        local size=$(du -h "$dest" | cut -f1)
        echo "✓ Already exists: $(basename $dest) ($size)"
        return 0
    fi

    echo "  Downloading: $(basename $dest)"
    mkdir -p "$(dirname "$dest")"

    if curl -L --fail --progress-bar --max-time 3600 -o "$dest" "$url"; then
        local size=$(du -h "$dest" | cut -f1)
        echo "  ✓ Downloaded: $(basename $dest) ($size)"
        return 0
    fi

    echo "  ✗ FAILED: $(basename $dest)"
    return 1
}

echo ""
echo "=========================================="
echo "Downloading Models..."
echo "=========================================="

echo ""
echo "[1/5] LTX-2.3 Checkpoint (dev-fp8)"
download_file \
    "https://huggingface.co/Lightricks/LTX-2.3-fp8/resolve/main/ltx-2.3-22b-dev-fp8.safetensors" \
    "/comfyui/models/checkpoints/ltx-2.3-22b-dev-fp8.safetensors"

echo ""
echo "[2/5] Gemma Text Encoder (fp4-mixed)"
download_file \
    "https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors" \
    "/comfyui/models/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors"

echo ""
echo "[3/5] Spatial Upscaler (2.3 v1.1)"
download_file \
    "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors" \
    "/comfyui/models/latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"

echo ""
echo "[4/5] Distilled LoRA (2.3)"
download_file \
    "https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled-lora-384.safetensors" \
    "/comfyui/models/loras/ltx-2.3-22b-distilled-lora-384.safetensors"

echo ""
echo "[5/5] Gemma Abliterated CLIP LoRA (prompt expansion, generated_audio only)"
download_file \
    "https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/loras/gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors" \
    "/comfyui/models/loras/gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors"

echo ""
echo "=========================================="
echo "Verifying Models..."
echo "=========================================="

for f in \
    "/comfyui/models/checkpoints/ltx-2.3-22b-dev-fp8.safetensors" \
    "/comfyui/models/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors" \
    "/comfyui/models/latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors" \
    "/comfyui/models/loras/ltx-2.3-22b-distilled-lora-384.safetensors" \
    "/comfyui/models/loras/gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors"
do
    if [ -f "$f" ]; then
        size=$(du -h "$f" | cut -f1)
        echo "✓ $(basename $f) ($size)"
    else
        echo "✗ MISSING: $(basename $f)"
    fi
done

echo ""
echo "=========================================="
echo "Starting ComfyUI..."
echo "=========================================="

cd /comfyui
python main.py --listen 0.0.0.0 --port 8188 --disable-auto-launch &

echo "Waiting for ComfyUI..."
sleep 15

for i in $(seq 1 30); do
    if curl -s http://127.0.0.1:8188/system_stats > /dev/null 2>&1; then
        echo "✓ ComfyUI is running!"
        break
    fi
    echo "  Waiting... ($i/30)"
    sleep 2
done

echo ""
echo "=========================================="
echo "Starting Handler..."
echo "=========================================="
cd /
python -u /handler.py
