"""
ComfyUI LTX-2.3 Video Serverless Handler for RunPod
Supports two modes:
1. Generated Audio: LTX-2.3 generates audio based on prompt (landscape default)
2. Custom Audio: Use pre-generated audio (e.g., from ElevenLabs) (portrait default)

Workflow node-ID mappings live in modify_workflow_generated_audio /
modify_workflow_custom_audio below. If the workflow JSON node IDs change,
update those functions in lockstep.
"""

import runpod
import json
import urllib.request
import urllib.error
import base64
import time
import os
import sys
import logging
import traceback
import subprocess
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
import random
import socket

class CustomFormatter(logging.Formatter):
    grey = "\x1b[38;20m"
    blue = "\x1b[34;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    format_str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    FORMATS = {
        logging.DEBUG: grey + format_str + reset,
        logging.INFO: blue + format_str + reset,
        logging.WARNING: yellow + format_str + reset,
        logging.ERROR: red + format_str + reset,
        logging.CRITICAL: bold_red + format_str + reset,
    }
    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, datefmt='%Y-%m-%d %H:%M:%S')
        return formatter.format(record)

def setup_logging():
    logger = logging.getLogger("LTX2-Handler")
    logger.setLevel(logging.DEBUG)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(CustomFormatter())
    logger.handlers = []
    logger.addHandler(console_handler)
    return logger

logger = setup_logging()

COMFYUI_HOST = "127.0.0.1"
COMFYUI_PORT = 8188
COMFYUI_URL = f"http://{COMFYUI_HOST}:{COMFYUI_PORT}"

DEFAULT_PARAMS_GENERATED = {
    "width": 1280,
    "height": 720,
    "frame_count": 121,
    "fps": 25,
    "cfg": 1.0,
    "seed": None,
    "timeout": 600,
    "img_compression": 18,
    "i2v_strength_first": 1.0,
    "i2v_strength_second": 0.7,
    "steps": None,
}

DEFAULT_PARAMS_CUSTOM_AUDIO = {
    "width": 720,
    "height": 1280,
    "fps": 24,
    "cfg": 1.0,
    "seed": None,
    "timeout": 600,
    "img_compression": 18,
    "i2v_strength_first": 1.0,
    "i2v_strength_second": 0.7,
    "steps": None,
}

DEFAULT_NEGATIVE_PROMPT = "pc game, console game, video game, cartoon, childish, ugly"

JSON_SIGMAS_FIRST = [0.85, 0.7250, 0.4219, 0.0]
JSON_SIGMAS_REFINE = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
JSON_STEPS_FIRST = len(JSON_SIGMAS_FIRST) - 1
JSON_STEPS_REFINE = len(JSON_SIGMAS_REFINE) - 1
JSON_STEPS_TOTAL = JSON_STEPS_FIRST + JSON_STEPS_REFINE


def _resample_sigmas(reference: list, new_step_count: int) -> str:
    n_sigmas = new_step_count + 1
    ref_len = len(reference)
    if n_sigmas == ref_len:
        return ", ".join(f"{s:g}" for s in reference)
    out = []
    for i in range(n_sigmas):
        pos = i * (ref_len - 1) / (n_sigmas - 1)
        lo = int(pos)
        hi = min(lo + 1, ref_len - 1)
        frac = pos - lo
        out.append(reference[lo] * (1 - frac) + reference[hi] * frac)
    return ", ".join(f"{v:g}" for v in out)


def _split_steps(total: int) -> tuple[int, int]:
    if total <= 0:
        raise ValueError(f"steps must be >= 1, got {total}")
    if total == JSON_STEPS_TOTAL:
        return (JSON_STEPS_FIRST, JSON_STEPS_REFINE)
    first = max(1, round(total * JSON_STEPS_FIRST / JSON_STEPS_TOTAL))
    refine = max(1, total - first)
    return (first, refine)

INFRA_FAILURE_WINDOW_SECONDS = int(os.getenv("INFRA_FAILURE_WINDOW_SECONDS", "600"))
INFRA_FAILURE_THRESHOLD = int(os.getenv("INFRA_FAILURE_THRESHOLD", "3"))
HARD_EXIT_ON_QUARANTINE = os.getenv("HARD_EXIT_ON_QUARANTINE", "false").lower() == "true"
INFRA_FAILURE_TIMESTAMPS: list[float] = []

INFRA_ERROR_CODES = {
    "COMFYUI_BOOT_TIMEOUT",
    "COMFYUI_UNREACHABLE",
    "WORKFLOW_QUEUE_FAILED",
    "WORKFLOW_TIMEOUT",
    "INTERNAL_ERROR",
}


def _worker_metadata() -> Dict[str, Any]:
    worker_id = (
        os.getenv("RUNPOD_WORKER_ID")
        or os.getenv("RUNPOD_POD_ID")
        or os.getenv("RUNPOD_MACHINE_ID")
    )
    return {
        "id": worker_id,
        "hostname": socket.gethostname(),
        "boot_id": os.getenv("RUNPOD_BOOT_ID"),
    }


def _record_infra_failure() -> int:
    now = time.time()
    INFRA_FAILURE_TIMESTAMPS.append(now)
    cutoff = now - INFRA_FAILURE_WINDOW_SECONDS
    while INFRA_FAILURE_TIMESTAMPS and INFRA_FAILURE_TIMESTAMPS[0] < cutoff:
        INFRA_FAILURE_TIMESTAMPS.pop(0)
    return len(INFRA_FAILURE_TIMESTAMPS)


def _failure_response(
    *,
    error_code: str,
    error_message: str,
    retryable: bool,
    infra_error: bool,
    elapsed_s: float,
    refresh_worker: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ok": False,
        "error": error_message,  # Backwards compatibility
        "error_code": error_code,
        "error_message": error_message,
        "retryable": retryable,
        "infra_error": infra_error,
        "worker": _worker_metadata(),
        "timings": {"elapsed_s": elapsed_s},
        "elapsed_time": elapsed_s,  # Backwards compatibility
    }
    if refresh_worker:
        payload["refresh_worker"] = True
    if extra:
        payload.update(extra)
    return payload


def _infra_failure_response(
    *,
    error_code: str,
    error_message: str,
    retryable: bool,
    elapsed_s: float,
    refresh_worker: bool = False,
) -> Dict[str, Any]:
    infra_count = _record_infra_failure()
    if infra_count >= INFRA_FAILURE_THRESHOLD:
        quarantine = _failure_response(
            error_code="WORKER_QUARANTINED",
            error_message=(
                f"Worker quarantined after {infra_count} infra failures in "
                f"{INFRA_FAILURE_WINDOW_SECONDS}s"
            ),
            retryable=True,
            infra_error=True,
            elapsed_s=elapsed_s,
            refresh_worker=True,
            extra={"infra_failure_count": infra_count},
        )
        logger.error(quarantine["error_message"])
        if HARD_EXIT_ON_QUARANTINE:
            logger.error("Exiting worker process due to quarantine threshold")
            os._exit(1)  # noqa: PLW1510
        return quarantine

    return _failure_response(
        error_code=error_code,
        error_message=error_message,
        retryable=retryable,
        infra_error=True,
        elapsed_s=elapsed_s,
        refresh_worker=refresh_worker,
        extra={"infra_failure_count": infra_count},
    )


def _classify_exception(exc: Exception) -> tuple[str, str, bool, bool, bool]:
    message = str(exc)
    lowered = message.lower()

    if isinstance(exc, TimeoutError):
        return ("WORKFLOW_TIMEOUT", message, True, True, True)

    if isinstance(exc, urllib.error.URLError):
        return ("COMFYUI_UNREACHABLE", message, True, True, True)

    if "workflow error" in lowered:
        return ("WORKFLOW_EXECUTION_ERROR", message, False, False, False)

    if "http error" in lowered and ("prompt" in lowered or "/prompt" in lowered):
        return ("WORKFLOW_QUEUE_FAILED", message, True, True, True)

    if "incorrect padding" in lowered or "invalid base64" in lowered:
        return ("INVALID_INPUT", message, False, False, False)

    if "missing required field" in lowered:
        return ("INVALID_INPUT", message, False, False, False)

    return ("INTERNAL_ERROR", message, True, True, True)


def _success_response(*, video_data: str, seed: Optional[int], elapsed_s: float, extra: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ok": True,
        "video": video_data,
        "seed": seed,
        "worker": _worker_metadata(),
        "timings": {"elapsed_s": elapsed_s},
        "elapsed_time": elapsed_s,  # Backwards compatibility
    }
    payload.update(extra)
    return payload

def log_separator(char="-", length=80):
    logger.info(char * length)

def log_section(title: str):
    log_separator("=")
    logger.info(f"  {title}")
    log_separator("=")

def wait_for_comfyui(timeout: int = 120) -> bool:
    logger.info(f"Waiting for ComfyUI server at {COMFYUI_URL}...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = urllib.request.urlopen(f"{COMFYUI_URL}/system_stats", timeout=5)
            if response.status == 200:
                logger.info("ComfyUI server is ready!")
                return True
        except Exception as e:
            logger.debug(f"Waiting... ({e})")
        time.sleep(2)
    logger.error(f"ComfyUI server did not start within {timeout} seconds")
    return False

def save_input_image(image_data: str, filename: str = "input_image.png") -> str:
    logger.info("Saving input image...")
    try:
        if "base64," in image_data:
            image_data = image_data.split("base64,")[1]
        image_bytes = base64.b64decode(image_data)
        filepath = f"/comfyui/input/{filename}"
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            f.write(image_bytes)
        file_size = os.path.getsize(filepath)
        logger.info(f"Saved input image to {filepath} ({file_size} bytes)")
        return filepath
    except Exception as e:
        logger.error(f"Failed to save input image: {e}")
        raise

def save_input_audio(audio_data: str, filename: str = "input_audio.mp3") -> Tuple[str, float]:
    logger.info("Saving input audio...")
    try:
        if "base64," in audio_data:
            audio_data = audio_data.split("base64,")[1]
        audio_bytes = base64.b64decode(audio_data)
        temp_filepath = f"/comfyui/input/temp_{filename}"
        filepath = f"/comfyui/input/{filename}"
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(temp_filepath, "wb") as f:
            f.write(audio_bytes)
        file_size = os.path.getsize(temp_filepath)
        logger.info(f"Saved temp audio to {temp_filepath} ({file_size} bytes)")

        # Check number of channels
        try:
            result = subprocess.run([
                "ffprobe", "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=channels",
                "-of", "default=noprint_wrappers=1:nokey=1",
                temp_filepath
            ], capture_output=True, text=True, timeout=30)
            channels = int(result.stdout.strip())
            logger.info(f"Audio channels: {channels}")
        except Exception as e:
            logger.warning(f"Could not determine audio channels: {e}")
            channels = 1  # Assume mono if detection fails

        # Convert mono to stereo if needed (LTX-2 Audio VAE requires stereo)
        if channels == 1:
            logger.info("Converting mono audio to stereo...")
            convert_result = subprocess.run([
                "ffmpeg", "-y", "-i", temp_filepath,
                "-ac", "2",  # Convert to 2 channels (stereo)
                "-ar", "44100",  # Standard sample rate
                filepath
            ], capture_output=True, text=True, timeout=60)
            if convert_result.returncode != 0:
                logger.error(f"FFmpeg conversion failed: {convert_result.stderr}")
                # Fall back to original file
                os.rename(temp_filepath, filepath)
            else:
                logger.info("Converted to stereo successfully")
                os.remove(temp_filepath)
        else:
            # Already stereo, just rename
            os.rename(temp_filepath, filepath)

        # Get duration from final file
        try:
            result = subprocess.run([
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                filepath
            ], capture_output=True, text=True, timeout=30)
            duration = float(result.stdout.strip())
            logger.info(f"Audio duration: {duration:.2f} seconds")
            return filepath, duration
        except Exception as e:
            logger.warning(f"Could not determine audio duration: {e}")
            return filepath, 4.0
    except Exception as e:
        logger.error(f"Failed to save input audio: {e}")
        raise

def load_workflow(workflow_name: str = "generated_audio") -> Dict:
    workflow_path = f"/workflow_{workflow_name}.json"
    if not os.path.exists(workflow_path):
        workflow_path = "/workflow.json"
    logger.info(f"Loading workflow from {workflow_path}...")
    try:
        with open(workflow_path, "r") as f:
            workflow = json.load(f)
        logger.info("Workflow loaded successfully")
        return workflow
    except Exception as e:
        logger.error(f"Failed to load workflow: {e}")
        raise

def _apply_steps(workflow: Dict, params: Dict, node_first: str, node_refine: str) -> None:
    steps = params.get("steps")
    if steps is None:
        return
    first, refine = _split_steps(int(steps))
    logger.warning(
        f"Overriding ManualSigmas via steps={steps} "
        f"(first={first}, refine={refine}; JSON default was {JSON_STEPS_FIRST}+{JSON_STEPS_REFINE}={JSON_STEPS_TOTAL}). "
        "Output may drift from Lightricks' calibrated schedule."
    )
    if node_first in workflow:
        workflow[node_first]["inputs"]["sigmas"] = _resample_sigmas(JSON_SIGMAS_FIRST, first)
    if node_refine in workflow:
        workflow[node_refine]["inputs"]["sigmas"] = _resample_sigmas(JSON_SIGMAS_REFINE, refine)


def _set_input(workflow: Dict, node_id: str, key: str, value) -> None:
    if node_id in workflow:
        workflow[node_id]["inputs"][key] = value


def modify_workflow_generated_audio(workflow: Dict, params: Dict) -> Dict:
    """Configure the generated-audio workflow for one job.

    Node-ID map (must stay in sync with workflow_generated_audio.json):
      269       LoadImage                  .image
      267:266   PrimitiveStringMultiline   .value  (user prompt → expander)
      267:247   CLIPTextEncode             .text   (negative)
      267:216   RandomNoise                .noise_seed (first-pass)
      267:237   RandomNoise                .noise_seed (refinement)
      267:225   PrimitiveInt               .value  (frame length)
      267:260   PrimitiveInt               .value  (fps)
      267:257   PrimitiveInt               .value  (width)
      267:258   PrimitiveInt               .value  (height)
      267:213   CFGGuider                  .cfg    (first-pass)
      267:231   CFGGuider                  .cfg    (refinement)
      267:248   LTXVPreprocess             .img_compression
      267:230   LTXVImgToVideoInplace      .strength (first-pass)
      267:249   LTXVImgToVideoInplace      .strength (refinement)
      267:211   ManualSigmas               .sigmas (first-pass schedule)
      267:252   ManualSigmas               .sigmas (refinement schedule)
    """
    logger.info("Configuring workflow for GENERATED AUDIO mode...")
    seed = params.get("seed")
    if seed is None or seed == -1:
        seed = random.randint(0, 2**31 - 1)
        logger.info(f"Generated random seed: {seed}")
        params["seed"] = seed

    _set_input(workflow, "269", "image", "input_image.png")
    _set_input(workflow, "267:266", "value", params["prompt"])
    _set_input(workflow, "267:247", "text", params.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT))
    _set_input(workflow, "267:216", "noise_seed", seed)
    _set_input(workflow, "267:237", "noise_seed", seed)
    _set_input(workflow, "267:225", "value", int(params["frame_count"]))
    _set_input(workflow, "267:260", "value", int(params["fps"]))
    _set_input(workflow, "267:257", "value", int(params["width"]))
    _set_input(workflow, "267:258", "value", int(params["height"]))
    _set_input(workflow, "267:213", "cfg", float(params["cfg"]))
    _set_input(workflow, "267:231", "cfg", float(params["cfg"]))
    _set_input(workflow, "267:248", "img_compression", int(params["img_compression"]))
    _set_input(workflow, "267:230", "strength", float(params["i2v_strength_first"]))
    _set_input(workflow, "267:249", "strength", float(params["i2v_strength_second"]))

    _apply_steps(workflow, params, "267:211", "267:252")
    return workflow


def modify_workflow_custom_audio(workflow: Dict, params: Dict, audio_duration: float) -> Dict:
    """Configure the custom-audio workflow for one job.

    Node-ID map (must stay in sync with workflow_custom_audio.json):
      269       LoadImage                  .image
      276       LoadAudio                  .audio
      340:319   PrimitiveStringMultiline   .value  (prompt)
      340:314   CLIPTextEncode             .text   (negative)
      340:285   RandomNoise                .noise_seed (first-pass)
      340:286   RandomNoise                .noise_seed (refinement)
      340:323   PrimitiveInt               .value  (fps)
      340:330   PrimitiveInt               .value  (width)
      340:324   PrimitiveInt               .value  (height)
      340:331   PrimitiveFloat             .value  (duration seconds; drives frame count)
      340:290   CFGGuider                  .cfg    (first-pass)
      340:315   CFGGuider                  .cfg    (refinement)
      340:334   LTXVPreprocess             .img_compression
      340:296   LTXVImgToVideoInplace      .strength (first-pass)
      340:325   LTXVImgToVideoInplace      .strength (refinement)
      340:289   ManualSigmas               .sigmas (first-pass schedule)
      340:308   ManualSigmas               .sigmas (refinement schedule)
    """
    logger.info("Configuring workflow for CUSTOM AUDIO mode...")
    seed = params.get("seed")
    if seed is None or seed == -1:
        seed = random.randint(0, 2**31 - 1)
        logger.info(f"Generated random seed: {seed}")
        params["seed"] = seed

    logger.info(f"Audio duration: {audio_duration:.2f}s @ {params['fps']}fps")

    _set_input(workflow, "269", "image", "input_image.png")
    _set_input(workflow, "276", "audio", "input_audio.mp3")
    _set_input(workflow, "340:319", "value", params["prompt"])
    _set_input(workflow, "340:314", "text", params.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT))
    _set_input(workflow, "340:285", "noise_seed", seed)
    _set_input(workflow, "340:286", "noise_seed", seed)
    _set_input(workflow, "340:323", "value", int(params["fps"]))
    _set_input(workflow, "340:330", "value", int(params["width"]))
    _set_input(workflow, "340:324", "value", int(params["height"]))
    _set_input(workflow, "340:331", "value", float(audio_duration))
    _set_input(workflow, "340:290", "cfg", float(params["cfg"]))
    _set_input(workflow, "340:315", "cfg", float(params["cfg"]))
    _set_input(workflow, "340:334", "img_compression", int(params["img_compression"]))
    _set_input(workflow, "340:296", "strength", float(params["i2v_strength_first"]))
    _set_input(workflow, "340:325", "strength", float(params["i2v_strength_second"]))

    _apply_steps(workflow, params, "340:289", "340:308")
    return workflow

def queue_prompt(workflow: Dict) -> str:
    logger.info("Queueing prompt to ComfyUI...")
    try:
        data = json.dumps({"prompt": workflow}).encode("utf-8")
        req = urllib.request.Request(
            f"{COMFYUI_URL}/prompt",
            data=data,
            headers={"Content-Type": "application/json"}
        )
        response = urllib.request.urlopen(req, timeout=30)
        result = json.loads(response.read().decode("utf-8"))
        prompt_id = result.get("prompt_id")
        logger.info(f"Prompt queued with ID: {prompt_id}")
        return prompt_id
    except Exception as e:
        logger.error(f"Failed to queue prompt: {e}")
        raise

def wait_for_completion(prompt_id: str, timeout: int = 600) -> Dict:
    logger.info(f"Waiting for completion (timeout: {timeout}s)...")
    start_time = time.time()
    last_progress = 0
    while time.time() - start_time < timeout:
        try:
            response = urllib.request.urlopen(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10)
            history = json.loads(response.read().decode("utf-8"))
            if prompt_id in history:
                outputs = history[prompt_id].get("outputs", {})
                status = history[prompt_id].get("status", {})
                if status.get("status_str") == "error":
                    error_msg = status.get("messages", [["Unknown error"]])[0]
                    logger.error(f"Workflow execution error: {error_msg}")
                    raise RuntimeError(f"Workflow error: {error_msg}")
                if outputs:
                    elapsed = time.time() - start_time
                    logger.info(f"Generation completed in {elapsed:.1f}s")
                    return outputs
            current_time = int(time.time() - start_time)
            if current_time % 10 == 0 and current_time != last_progress:
                logger.info(f"Progress: {current_time}s elapsed...")
                last_progress = current_time
        except urllib.error.URLError as e:
            logger.debug(f"Status check error: {e}")
        except RuntimeError:
            raise
        except Exception as e:
            logger.debug(f"Status check error: {e}")
        time.sleep(1)
    logger.error(f"Generation timed out after {timeout}s")
    raise TimeoutError(f"Generation timed out after {timeout} seconds")

def get_output_video(outputs: Dict) -> Optional[str]:
    logger.info("Extracting output video...")
    for node_id, node_output in outputs.items():
        for key in ["gifs", "videos", "video", "images", "files"]:
            if key in node_output:
                items = node_output[key]
                if not isinstance(items, list):
                    items = [items]
                for item in items:
                    if isinstance(item, dict):
                        filename = item.get("filename")
                        subfolder = item.get("subfolder", "")
                    elif isinstance(item, str):
                        filename = item
                        subfolder = ""
                    else:
                        continue
                    if not filename:
                        continue
                    if subfolder:
                        filepath = f"/comfyui/output/{subfolder}/{filename}"
                    else:
                        filepath = f"/comfyui/output/{filename}"
                    if os.path.exists(filepath):
                        file_size = os.path.getsize(filepath)
                        logger.info(f"Found output video: {filepath} ({file_size} bytes)")
                        with open(filepath, "rb") as f:
                            video_data = base64.b64encode(f.read()).decode("utf-8")
                        return video_data
    output_dir = "/comfyui/output"
    if os.path.exists(output_dir):
        for root, dirs, files in os.walk(output_dir):
            for file in sorted(files, reverse=True):
                if file.endswith(('.mp4', '.webm', '.gif', '.avi', '.mov')):
                    filepath = os.path.join(root, file)
                    file_size = os.path.getsize(filepath)
                    logger.info(f"Found video file: {filepath} ({file_size} bytes)")
                    with open(filepath, "rb") as f:
                        video_data = base64.b64encode(f.read()).decode("utf-8")
                    return video_data
    logger.warning("No output video found in results")
    return None

def handler(job: Dict) -> Dict:
    job_id = job.get("id", "unknown")
    log_section(f"LTX-2 VIDEO GENERATION JOB: {job_id}")
    start_time = time.time()
    try:
        job_input = job.get("input", {})
        if "image" not in job_input:
            return _failure_response(
                error_code="INVALID_INPUT",
                error_message="Missing required field: image",
                retryable=False,
                infra_error=False,
                elapsed_s=round(time.time() - start_time, 3),
            )
        if "prompt" not in job_input:
            return _failure_response(
                error_code="INVALID_INPUT",
                error_message="Missing required field: prompt",
                retryable=False,
                infra_error=False,
                elapsed_s=round(time.time() - start_time, 3),
            )

        has_custom_audio = "audio" in job_input and job_input["audio"]
        mode = "custom_audio" if has_custom_audio else "generated_audio"
        logger.info(f"Mode: {mode.upper()}")

        defaults = DEFAULT_PARAMS_CUSTOM_AUDIO if has_custom_audio else DEFAULT_PARAMS_GENERATED
        params = {
            "image": job_input["image"],
            "prompt": job_input["prompt"],
            "negative_prompt": job_input.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT),
            "width": job_input.get("width", defaults["width"]),
            "height": job_input.get("height", defaults["height"]),
            "fps": job_input.get("fps", defaults["fps"]),
            "cfg": job_input.get("cfg", defaults["cfg"]),
            "seed": job_input.get("seed", defaults["seed"]),
            "timeout": job_input.get("timeout", defaults["timeout"]),
            "img_compression": job_input.get("img_compression", defaults["img_compression"]),
            "i2v_strength_first": job_input.get("i2v_strength_first", defaults["i2v_strength_first"]),
            "i2v_strength_second": job_input.get("i2v_strength_second", defaults["i2v_strength_second"]),
            "steps": job_input.get("steps", defaults["steps"]),
        }
        if not has_custom_audio:
            params["frame_count"] = job_input.get("frame_count", DEFAULT_PARAMS_GENERATED["frame_count"])

        logger.info("Input parameters:")
        logger.info(f"  Prompt: {params['prompt'][:100]}...")
        logger.info(f"  Resolution: {params['width']}x{params['height']}")
        logger.info(f"  Steps: {params['steps'] or 'JSON-default (3+8=11)'}, CFG: {params['cfg']}, FPS: {params['fps']}")
        logger.info(f"  Seed: {params['seed'] or 'random'}")
        logger.info(f"  I2V Strength: first={params['i2v_strength_first']}, second={params['i2v_strength_second']}")

        if not wait_for_comfyui():
            return _infra_failure_response(
                error_code="COMFYUI_BOOT_TIMEOUT",
                error_message="ComfyUI server not available",
                retryable=True,
                elapsed_s=round(time.time() - start_time, 3),
                refresh_worker=True,
            )

        save_input_image(params["image"])

        audio_duration = None
        if has_custom_audio:
            _, audio_duration = save_input_audio(job_input["audio"])
            workflow = load_workflow("custom_audio")
            workflow = modify_workflow_custom_audio(workflow, params, audio_duration)
        else:
            workflow = load_workflow("generated_audio")
            workflow = modify_workflow_generated_audio(workflow, params)

        prompt_id = queue_prompt(workflow)
        outputs = wait_for_completion(prompt_id, params["timeout"])
        video_data = get_output_video(outputs)

        if not video_data:
            return _failure_response(
                error_code="NO_OUTPUT_VIDEO",
                error_message="No video output generated",
                retryable=False,
                infra_error=False,
                elapsed_s=round(time.time() - start_time, 3),
            )

        elapsed = time.time() - start_time
        log_section("JOB COMPLETED SUCCESSFULLY")
        logger.info(f"Total time: {elapsed:.1f}s")

        result = _success_response(
            video_data=video_data,
            seed=params["seed"],
            elapsed_s=round(elapsed, 3),
            extra={
                "mode": mode,
                "parameters": {
                    "prompt": params["prompt"],
                    "width": params["width"],
                    "height": params["height"],
                    "steps": params["steps"],
                    "cfg": params["cfg"],
                    "fps": params["fps"],
                    "img_compression": params["img_compression"],
                    "i2v_strength_first": params["i2v_strength_first"],
                    "i2v_strength_second": params["i2v_strength_second"],
                },
            },
        )
        if audio_duration:
            result["audio_duration"] = audio_duration
            result["parameters"]["frame_count"] = int(audio_duration * params["fps"]) + 1
        else:
            result["parameters"]["frame_count"] = params["frame_count"]
        return result

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"Job failed after {elapsed:.1f}s: {str(e)}")
        trace = traceback.format_exc()
        logger.error(trace)

        error_code, error_message, retryable, infra_error, refresh_worker = _classify_exception(e)
        elapsed_s = round(elapsed, 3)

        if infra_error or error_code in INFRA_ERROR_CODES:
            return _infra_failure_response(
                error_code=error_code,
                error_message=error_message,
                retryable=retryable,
                elapsed_s=elapsed_s,
                refresh_worker=refresh_worker,
            )

        return _failure_response(
            error_code=error_code,
            error_message=error_message,
            retryable=retryable,
            infra_error=infra_error,
            elapsed_s=elapsed_s,
            extra={"traceback": trace},
        )

if __name__ == "__main__":
    log_section("LTX-2 VIDEO SERVERLESS HANDLER STARTING")
    logger.info(f"ComfyUI URL: {COMFYUI_URL}")
    logger.info(f"Supported modes: generated_audio, custom_audio")
    runpod.serverless.start({"handler": handler})
