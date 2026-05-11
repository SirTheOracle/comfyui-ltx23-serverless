# ComfyUI LTX-2.3 Video Serverless Endpoint

RunPod serverless image for **image-to-video** generation using Lightricks **LTX-2.3** (dev-fp8 + distilled LoRA + spatial upscaler v1.1).
Two modes: **generated audio** (model invents audio from the prompt) and **custom audio** (use a pre-generated track, e.g. ElevenLabs TTS for lip-sync).

## Docker Image
`sirdrafton/comfyui-ltx23-serverless:latest`

Built by GitHub Actions on every push to `main`. Also tagged with the commit SHA.

## Model files (auto-downloaded on first start)
| File | Purpose | Source |
|---|---|---|
| `ltx-2.3-22b-dev-fp8.safetensors` | Main checkpoint (image + audio model) | `Lightricks/LTX-2.3-fp8` |
| `gemma_3_12B_it_fp4_mixed.safetensors` | Text encoder | `Comfy-Org/ltx-2` |
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | Spatial upscaler | `Lightricks/LTX-2.3` |
| `ltx-2.3-22b-distilled-lora-384.safetensors` | Distilled video LoRA | `Lightricks/LTX-2.3` |
| `gemma-3-12b-it-abliterated_lora_rank64_bf16.safetensors` | CLIP LoRA for prompt expansion (generated-audio only) | `Comfy-Org/ltx-2` |

## API Usage

### Generated audio (landscape default 1280×720)
```json
{
  "input": {
    "image": "<base64_encoded_image>",
    "prompt": "Description of motion/action",
    "negative_prompt": "pc game, console game, video game, cartoon, childish, ugly",
    "width": 1280,
    "height": 720,
    "frame_count": 121,
    "fps": 25,
    "cfg": 1.0,
    "seed": null,
    "steps": null,
    "img_compression": 18,
    "i2v_strength_first": 1.0,
    "i2v_strength_second": 0.7
  }
}
```

### Custom audio (portrait default 720×1280)
Provide an `audio` field with a base64-encoded mp3. Duration is read via `ffprobe` and drives the video length automatically — do not pass `frame_count`.
```json
{
  "input": {
    "image": "<base64_encoded_image>",
    "audio": "<base64_encoded_mp3>",
    "prompt": "Description of motion/action",
    "width": 720,
    "height": 1280,
    "fps": 24,
    "cfg": 1.0,
    "seed": null,
    "i2v_strength_first": 1.0,
    "i2v_strength_second": 0.7
  }
}
```

## Steps API
`steps` is **optional**. When omitted, the workflow uses Lightricks' calibrated `ManualSigmas` schedule (3 first-pass + 8 refinement = 11 total). When provided, the handler splits the count using the same 3:8 ratio and resamples both sigma schedules by index-interpolation (preserves shape). A `WARNING` is logged whenever the override is active.

## Response shape
```json
{
  "ok": true,
  "video": "<base64_encoded_mp4>",
  "seed": 12345,
  "mode": "generated_audio | custom_audio",
  "parameters": { /* echoed back */ },
  "audio_duration": 4.5,
  "timings": { "elapsed_s": 87.4 },
  "worker": { "id": "...", "hostname": "...", "boot_id": "..." }
}
```

Failures return `ok: false` with an `error_code` and `retryable` flag — see `handler.py` for the full taxonomy.

## ComfyUI version
Pinned to `v0.21.0` (built-in `ComfyMathExpression`, `TextGenerateLTX2Prompt`, `LTXVImgToVideoInplace`, LTX-2 audio VAE nodes).

## Custom nodes installed
- [`Lightricks/ComfyUI-LTXVideo`](https://github.com/Lightricks/ComfyUI-LTXVideo) — most LTX-2.3 ops are now upstream in ComfyUI core; this is kept for compatibility/extras.
- [`Kosinkadink/ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
- [`kijai/ComfyUI-KJNodes`](https://github.com/kijai/ComfyUI-KJNodes) — provides `ResizeImageMaskNode`, `ResizeImagesByLongerEdge`.
- [`pythongosssss/ComfyUI-Custom-Scripts`](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)
