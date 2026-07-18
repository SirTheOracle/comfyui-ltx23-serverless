#!/bin/bash
# LTX-2.3 serverless worker startup.
#
# Models live in Cloudflare R2 and are pulled in parallel with aria2c + SHA-256 validation.
# PRIMARY source is the R2 S3 API endpoint (r2.cloudflarestorage.com, SigV4-presigned):
# the S3 data plane has no CDN throttle (~630 MB/s measured). The Cloudflare custom-domain
# mirror (models.anim8e2e.ai) routes through the CDN proxy, which throttles sustained
# multi-GB pulls to <1 MB/s on the free plan and crash-loops the boot — so it is only a
# FALLBACK, ahead of HuggingFace (whose Xet path also throttles). ~48 GB per cold boot.
# See .dev/proposals/debug-ltx23-xet-crashloop (headless_factory repo).
#
# IMPORTANT: do NOT trust file size alone for "download complete". aria2 pre-allocates
# the destination to full size immediately, so a stalled partial looks complete by size.
# Integrity is enforced by aria2 --checksum=sha-256; size is only a cheap secondary guard.

echo "=========================================="
echo "Starting ComfyUI LTX-2.3 Video Worker"
echo "=========================================="

MODELS_DIR="${MODELS_DIR:-/comfyui/models}"
R2_BASE="${R2_BASE:-https://models.anim8e2e.ai}"   # CDN custom-domain mirror (fallback; CDN-throttled)
PER_FILE_BUDGET="${PER_FILE_BUDGET:-1200}"          # hard per-file wall-clock cap (seconds)
SPEED_FLOOR="${SPEED_FLOOR:-1M}"                     # abort+retry a source that trickles below this

# R2 S3 API endpoint — PRIMARY source (bypasses the Cloudflare CDN proxy throttle).
# Credentials are injected as RunPod endpoint env vars (Object-Read-only token), never baked
# into the image. If any are unset, presign_s3 returns nothing and we fall back to R2_BASE/HF.
R2_S3_ENDPOINT="${R2_S3_ENDPOINT:-}"                 # e.g. https://<account>.r2.cloudflarestorage.com
R2_S3_BUCKET="${R2_S3_BUCKET:-anim8-ltx23-models}"
R2_S3_ACCESS_KEY_ID="${R2_S3_ACCESS_KEY_ID:-}"
R2_S3_SECRET_ACCESS_KEY="${R2_S3_SECRET_ACCESS_KEY:-}"

# Presign an R2 object as a 1-hour GET URL (SigV4, Python stdlib only — no boto3 dependency).
# Prints the URL on success; prints nothing and returns 1 if creds are absent.
presign_s3() {
    local key="$1"
    { [ -z "$R2_S3_ENDPOINT" ] || [ -z "$R2_S3_ACCESS_KEY_ID" ] || [ -z "$R2_S3_SECRET_ACCESS_KEY" ]; } && return 1
    KEY="$key" python3 - <<'PYEOF'
import os, hashlib, hmac, datetime, urllib.parse
endpoint = os.environ["R2_S3_ENDPOINT"].rstrip("/"); bucket = os.environ["R2_S3_BUCKET"]; key = os.environ["KEY"]
ak = os.environ["R2_S3_ACCESS_KEY_ID"]; sk = os.environ["R2_S3_SECRET_ACCESS_KEY"]
region, service = "auto", "s3"
host = urllib.parse.urlparse(endpoint).netloc
now = datetime.datetime.now(datetime.timezone.utc)
amzdate = now.strftime("%Y%m%dT%H%M%SZ"); datestamp = now.strftime("%Y%m%d")
scope = f"{datestamp}/{region}/{service}/aws4_request"
uri = "/" + urllib.parse.quote(f"{bucket}/{key}")
qp = {"X-Amz-Algorithm": "AWS4-HMAC-SHA256", "X-Amz-Credential": f"{ak}/{scope}",
      "X-Amz-Date": amzdate, "X-Amz-Expires": "3600", "X-Amz-SignedHeaders": "host"}
qs = "&".join(f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}" for k, v in sorted(qp.items()))
creq = f"GET\n{uri}\n{qs}\nhost:{host}\n\nhost\nUNSIGNED-PAYLOAD"
def _s(k, m): return hmac.new(k, m.encode(), hashlib.sha256).digest()
sts = f"AWS4-HMAC-SHA256\n{amzdate}\n{scope}\n{hashlib.sha256(creq.encode()).hexdigest()}"
kx = _s(_s(_s(_s(("AWS4" + sk).encode(), datestamp), region), service), "aws4_request")
sig = hmac.new(kx, sts.encode(), hashlib.sha256).hexdigest()
print(f"{endpoint}{uri}?{qs}&X-Amz-Signature={sig}")
PYEOF
}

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
    local s3url
    s3url="$(presign_s3 "$base")"        # PRIMARY: R2 S3 data plane (no CDN throttle)
    [ -n "$s3url" ] && srcs+=("$s3url")
    [ -n "$R2_BASE" ] && srcs+=("${R2_BASE}/${base}")   # FALLBACK: R2 CDN custom domain
    srcs+=("https://huggingface.co/${hf}")              # FALLBACK: HuggingFace

    local src label attempt
    for src in "${srcs[@]}"; do
        case "$src" in
            *.r2.cloudflarestorage.com/*) label="R2-S3" ;;
            *://models.anim8e2e.ai/*)     label="R2-CDN" ;;
            *)                            label="HF" ;;
        esac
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
echo "Downloading models (R2 S3 primary → R2 CDN → HF fallback)..."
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
