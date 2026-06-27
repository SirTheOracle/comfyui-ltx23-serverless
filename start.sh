#!/bin/bash
# LTX-2.3 serverless worker startup.
#
# Models are mirrored to Cloudflare R2 (models.anim8e2e.ai) and pulled in parallel
# with aria2c + SHA-256 validation. HuggingFace is a FALLBACK only: its Xet large-file
# path intermittently throttles to <1 MB/s, which — combined with RunPod's serverless
# boot kill-window — crash-loops workers that re-download ~48 GB on every cold boot.
# See .dev/proposals/debug-ltx23-xet-crashloop (headless_factory repo).
#
# IMPORTANT: do NOT trust file size alone for "download complete". aria2 pre-allocates
# the destination to full size immediately, so a stalled partial looks complete by size.
# Integrity is enforced by aria2 --checksum=sha-256; size is only a cheap secondary guard.

echo "=========================================="
echo "Starting ComfyUI LTX-2.3 Video Worker"
echo "=========================================="

MODELS_DIR="${MODELS_DIR:-/comfyui/models}"
R2_BASE="${R2_BASE:-https://models.anim8e2e.ai}"   # primary source; set empty to force HF-only
PER_FILE_BUDGET="${PER_FILE_BUDGET:-1200}"          # hard per-file wall-clock cap (seconds)
SPEED_FLOOR="${SPEED_FLOOR:-1M}"                     # abort+retry a source that trickles below this

# basename | dest-subdir | size(bytes) | sha256 | huggingface resolve path
# Sizes + SHA-256 verified live from HF LFS metadata on 2026-06-27.
read -r -d '' MODELS <<'EOF'
ltx-2.3-22b-dev-fp8.safetensors|checkpoints|29145431166|28606c5b5a06ce56f896d4dfcb20f212739e07a68fbe48e53638188449d26450|Lightricks/LTX-2.3-fp8/resolve/main/ltx-2.3-22b-dev-fp8.safetensors
gemma_3_12B_it_fp4_mixed.safetensors|text_encoders|9447702218|aaca463d11e6d8d2a4bdb0d6299214c15ef78a3f73e0ef8113d5a9d0219b3f6d|Comfy-Org/ltx-2/resolve/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors
ltx-2.3-spatial-upscaler-x2-1.1.safetensors|latent_upscale_models|995743560|5f416311fa8172b65af67530758964708d29a317b830d689a51143b7f91913ed|Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors
ltx-2.3-22b-distilled-lora-384.safetensors|loras|7605507256|2943ab994f3c9d88052e5a2a34cca14e4a2dfc36b1d8c407931d52d5c25dd72b|Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled-lora-384.safetensors
gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors|loras|628203616|87bcabeac9bec9f374232b5122d6511c2b2112d479e50176149e944b3712eb4a|Comfy-Org/ltx-2/resolve/main/split_files/loras/gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors
EOF

download_model() {
    local base="$1" subdir="$2" size="$3" sha="$4" hf="$5"
    local dir="${MODELS_DIR}/${subdir}"
    local dest="${dir}/${base}"
    mkdir -p "$dir"

    # Already present at exact size? Fresh downloads are checksum-validated, so an
    # exact-size existing file is a safe skip (helps warm disk / re-entrant boots).
    if [ -f "$dest" ] && [ "$(stat -c%s "$dest" 2>/dev/null || echo 0)" = "$size" ]; then
        echo "  ✓ present: $base"
        return 0
    fi
    rm -f "$dest" "$dest.aria2"

    local -a srcs=()
    [ -n "$R2_BASE" ] && srcs+=("${R2_BASE}/${base}")
    srcs+=("https://huggingface.co/${hf}")

    local src label attempt
    for src in "${srcs[@]}"; do
        case "$src" in *://models.anim8e2e.ai/*) label="R2" ;; *) label="HF" ;; esac
        attempt=1
        while [ "$attempt" -le 3 ]; do
            echo "  ↓ ${base} from ${label} (attempt ${attempt})"
            if timeout "$PER_FILE_BUDGET" aria2c \
                    -x16 -s16 -k1M -c \
                    --checksum="sha-256=${sha}" \
                    --lowest-speed-limit="$SPEED_FLOOR" \
                    --max-tries=2 --retry-wait=5 --timeout=60 \
                    --console-log-level=warn --summary-interval=0 \
                    -d "$dir" -o "$base" "$src" \
               && [ "$(stat -c%s "$dest" 2>/dev/null || echo 0)" = "$size" ]; then
                echo "  ✓ ${base} (${label}, sha256 verified)"
                return 0
            fi
            echo "  ⚠ ${base} failed/invalid from ${label} (attempt ${attempt}); cleaning + retrying"
            rm -f "$dest" "$dest.aria2"
            attempt=$((attempt + 1))
            sleep $((attempt * 5))
        done
    done
    echo "  ✗ FAILED all sources: ${base}"
    return 1
}

echo ""
echo "=========================================="
echo "Downloading models (R2 primary, HF fallback)..."
echo "=========================================="
fail=0
while IFS='|' read -r base subdir size sha hf; do
    [ -z "$base" ] && continue
    download_model "$base" "$subdir" "$size" "$sha" "$hf" || fail=1
done < <(printf '%s\n' "$MODELS")

echo ""
echo "=========================================="
echo "Verifying models (fail-hard before ComfyUI)..."
echo "=========================================="
missing=0
while IFS='|' read -r base subdir size sha hf; do
    [ -z "$base" ] && continue
    dest="${MODELS_DIR}/${subdir}/${base}"
    actual=$(stat -c%s "$dest" 2>/dev/null || echo 0)
    if [ "$actual" = "$size" ]; then
        echo "✓ $base"
    else
        echo "✗ MISSING/incomplete: $base ($actual/$size)"
        missing=1
    fi
done < <(printf '%s\n' "$MODELS")

if [ "$fail" = "1" ] || [ "$missing" = "1" ]; then
    echo "FATAL: model set incomplete — exiting so RunPod replaces this worker (never serve half-initialized)."
    exit 1
fi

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
