"""
Arabic speech-to-text service (Whisper large-v3-turbo Arabic, CTranslate2 INT8).

Run with the STT virtual environment:
    C:\\Users\\GIN515\\Desktop\\scrapy\\scrape\\Scripts\\python.exe voice\\stt_server.py

Endpoints (http://127.0.0.1:8001):
    GET  /health
    POST /transcribe?language=ar     body = raw audio bytes (wav/mp3/m4a/ogg/flac/webm)
                                     language = ar | en | auto
"""

import os
import site
from pathlib import Path

# ==========================================
# REGISTER NVIDIA CUDA DLL DIRECTORIES
# (must run before faster_whisper / ctranslate2 are imported)
# ==========================================

_DLL_HANDLES = []

for site_dir in site.getsitepackages():
    nvidia_dir = Path(site_dir) / "nvidia"

    if nvidia_dir.exists():
        dll_dirs = {dll.parent for dll in nvidia_dir.rglob("*.dll")}

        for dll_dir in dll_dirs:
            _DLL_HANDLES.append(os.add_dll_directory(str(dll_dir)))
            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ["PATH"]

# ==========================================
# IMPORTS
# ==========================================

import io
import json
import threading
import time

import anyio
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

from win_perf import disable_power_throttling

# Full speed even when this window is in the background (see win_perf.py).
print("Power throttling disabled:", disable_power_throttling())

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_REPO = "Omar10lfc/whisper-large-v3-turbo-arabic-ct2-int8"
DEVICE = os.getenv("STT_DEVICE", "cuda")
COMPUTE_TYPE = os.getenv("STT_COMPUTE_TYPE", "int8")
HOST = os.getenv("STT_HOST", "127.0.0.1")
PORT = int(os.getenv("STT_PORT", "8001"))

# Steers Arabic transcripts towards digits and gazette spelling. In an A/B test it
# turned "اربعه ... الفين وخمسه وعشرين" into "4 ... 2025" and fixed "رغم" -> "رقم",
# with no invented text. Set STT_INITIAL_PROMPT=0 to turn it off.
INITIAL_PROMPT_AR = (
    "سؤال عن الجريدة الرسمية اللبنانية: ما هو القرار رقم 4 لعام 2025؟ "
    "المرسوم رقم 13150، العدد 15، المادة 12 من القانون رقم 123، مجلس الوزراء."
)
USE_INITIAL_PROMPT = os.getenv("STT_INITIAL_PROMPT", "1") != "0"

# The model repo is missing this file; without it faster-whisper feeds
# 80 mel bins instead of the 128 this model expects.
PREPROCESSOR_CONFIG = {
    "chunk_length": 30,
    "feature_extractor_type": "WhisperFeatureExtractor",
    "feature_size": 128,
    "hop_length": 160,
    "n_fft": 400,
    "n_samples": 480000,
    "nb_max_frames": 3000,
    "padding_side": "right",
    "padding_value": 0.0,
    "processor_class": "WhisperProcessor",
    "return_attention_mask": False,
    "sampling_rate": 16000,
}

# ==========================================
# LOAD MODEL (once, at startup)
# ==========================================


def load_model() -> WhisperModel:
    model_dir = Path(snapshot_download(MODEL_REPO, local_files_only=True))

    config_path = model_dir / "preprocessor_config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(PREPROCESSOR_CONFIG, indent=2), encoding="utf-8")
        print(f"Created missing {config_path}")

    print(f"Loading Whisper on {DEVICE} ({COMPUTE_TYPE})...")
    return WhisperModel(str(model_dir), device=DEVICE, compute_type=COMPUTE_TYPE)


model = load_model()
_lock = threading.Lock()  # one transcription at a time on the GPU

print("Whisper model is ready.")

# ==========================================
# API
# ==========================================

app = FastAPI(title="Arabic STT")


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "model": MODEL_REPO}


@app.post("/transcribe")
async def transcribe(request: Request, language: str = "ar"):
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio body.")

    lang = None if language.lower() == "auto" else language.lower()

    # Run the blocking GPU work in a worker thread.
    return await anyio.to_thread.run_sync(_transcribe_sync, audio_bytes, lang)


def _transcribe_sync(audio_bytes: bytes, lang):
    start = time.perf_counter()
    try:
        with _lock:
            segments, info = model.transcribe(
                io.BytesIO(audio_bytes),
                language=lang,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
                initial_prompt=INITIAL_PROMPT_AR if (lang == "ar" and USE_INITIAL_PROMPT) else None,
            )
            # The generator does the actual decoding; consume it inside the lock.
            text = " ".join(s.text.strip() for s in segments).strip()
            text = text.rstrip("،,").strip()  # the prompt style sometimes leaves a trailing comma
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not transcribe audio: {e}")

    elapsed = time.perf_counter() - start
    print(f"[stt] {info.duration:.1f}s audio -> {elapsed:.2f}s | {text[:80]}")

    return {
        "text": text,
        "language": info.language,
        "duration": round(info.duration, 2),
        "elapsed": round(elapsed, 2),
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
