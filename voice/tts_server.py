"""
Arabic/English text-to-speech service (Chatterbox Multilingual, Resemble AI, MIT).

Run with the TTS virtual environment:
    C:\\Users\\GIN515\\Desktop\\scrapy\\chatterbox_env\\Scripts\\python.exe voice\\tts_server.py

Endpoints (http://127.0.0.1:8002):
    GET  /health
    POST /speak    JSON {"text": "...", "language": "ar" | "en" | null}
                   -> audio/wav (204 if nothing speakable is left after cleaning)

The voice is cloned once at startup from TTS_REFERENCE_AUDIO.
RAG output is cleaned before speaking: citations, URLs, markdown and tables
are removed, and numbers are written out as words (when num2words is installed).
"""

import io
import os
import re
import threading
import time
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from chatterbox.mtl_tts import ChatterboxMultilingualTTS

from win_perf import disable_power_throttling

try:
    from num2words import num2words
except ImportError:  # optional: digits are spoken as-is without it
    num2words = None

# Full speed even when this window is in the background (see win_perf.py).
print("Power throttling disabled:", disable_power_throttling())

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE_AUDIO = os.getenv(
    "TTS_REFERENCE_AUDIO", os.path.join(PROJECT_ROOT, "melissa.wav")
)
HOST = os.getenv("TTS_HOST", "127.0.0.1")
PORT = int(os.getenv("TTS_PORT", "8002"))

# Tuned for accuracy (see TTS_SETUP_NOTES.txt): ~0.8% character errors.
TEMPERATURE = 0.5
CFG_WEIGHT = 0.7
EXAGGERATION = 0.5
REPETITION_PENALTY = 1.5
MIN_P = 0.1

MAX_SPEECH_CHARS = 1500     # longer answers are cut at a sentence boundary
MAX_SENTENCE_CHARS = 200    # each generate() call stays short and stable
MIN_SENTENCE_CHARS = 20     # tiny fragments are merged with a neighbour
SILENCE_BETWEEN_SECONDS = 0.15

# ==========================================
# LOAD MODEL (once, at startup)
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
if device == "cpu":
    print(
        "WARNING: running on CPU, generation will be very slow. "
        "Check that torch 2.7.1+cu128 is installed in chatterbox_env."
    )

print("Loading Chatterbox Multilingual...")
model = ChatterboxMultilingualTTS.from_pretrained(device=device)

print(f"Preparing voice from {REFERENCE_AUDIO} ...")
model.prepare_conditionals(REFERENCE_AUDIO, exaggeration=EXAGGERATION)

_lock = threading.Lock()  # one generation at a time on the GPU

if num2words is None:
    print("NOTE: num2words not installed; numbers will be spoken as digits.")
print("Chatterbox is ready.")

# ==========================================
# TEXT CLEANING
# ==========================================

ARABIC_CHAR = re.compile(r"[\u0600-\u06FF]")
LATIN_CHAR = re.compile(r"[A-Za-z]")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def detect_language(text: str) -> str:
    arabic = len(ARABIC_CHAR.findall(text))
    latin = len(LATIN_CHAR.findall(text))
    return "ar" if arabic >= latin else "en"


def _numbers_to_words(text: str, lang: str) -> str:
    if num2words is None:
        return text

    text = text.translate(ARABIC_DIGITS)
    text = re.sub(r"(?<=\d)[,٬](?=\d{3}\b)", "", text)  # 1,234 -> 1234

    def repl(match: re.Match) -> str:
        raw = match.group(0)
        try:
            value = float(raw) if "." in raw else int(raw)
            return " " + num2words(value, lang=lang) + " "
        except Exception:
            return raw

    return re.sub(r"\d+(?:\.\d+)?", repl, text)


def clean_markup(text: str) -> str:
    """Remove what should not be read aloud: citations, URLs, markdown, tables."""
    # Citations and links
    text = re.sub(r"\[\s*source\s*:[^\]]*\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)            # [label](url) -> label
    text = re.sub(r"\[[^\]]*(?:page|صفحة|\.pdf|\.md|\.docx)[^\]]*\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "|" in stripped:                                          # markdown table rows
            continue
        if stripped.lower().startswith(("_expression", "expression:")):
            continue
        stripped = re.sub(r"^#{1,6}\s*", "", stripped)               # headings
        stripped = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", stripped)    # bullets / numbered lists
        stripped = re.sub(r"\*\*|__|`|\*", "", stripped)             # markdown emphasis
        stripped = re.sub(r"\(\s*\)|\[\s*\]", " ", stripped).strip() # leftovers from removed links
        stripped = re.sub(r"[\s—–-]+$", "", stripped)                # dangling dash after a removed URL
        if not stripped:
            continue
        if stripped[-1] not in ".!?؟؛:،,":
            stripped += "."                                          # pause between lines / list items
        lines.append(stripped)
    return "\n".join(lines)


def normalize_for_speech(text: str, language: Optional[str] = None) -> tuple[str, str]:
    """Clean the text, pick the language (from the cleaned text), spell out numbers."""
    text = clean_markup(text)
    lang = (language or detect_language(text)).lower()
    text = _numbers_to_words(text, lang)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([.,!?؟،؛:])", r"\1", text)
    return text.strip(), lang


def _split_long(sentence: str) -> list[str]:
    """Split a sentence longer than MAX_SENTENCE_CHARS at commas, then at words."""
    if len(sentence) <= MAX_SENTENCE_CHARS:
        return [sentence]

    pieces, current = [], ""
    for part in re.split(r"(?<=[،,;:])\s+", sentence):
        if current and len(current) + len(part) + 1 > MAX_SENTENCE_CHARS:
            pieces.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        pieces.append(current)

    out = []
    for piece in pieces:
        while len(piece) > MAX_SENTENCE_CHARS:
            cut = piece.rfind(" ", 0, MAX_SENTENCE_CHARS)
            cut = cut if cut > 0 else MAX_SENTENCE_CHARS
            out.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            out.append(piece)
    return out


def split_sentences(text: str) -> list[str]:
    raw = []
    for line in text.splitlines():
        raw.extend(s.strip() for s in re.split(r"(?<=[.!?؟؛])\s+", line) if s.strip())

    # Merge fragments that are too short to sound natural on their own.
    merged = []
    for sentence in raw:
        if merged and (len(merged[-1]) < MIN_SENTENCE_CHARS or len(sentence) < MIN_SENTENCE_CHARS):
            merged[-1] = f"{merged[-1]} {sentence}"
        else:
            merged.append(sentence)

    chunks = [piece for sentence in merged for piece in _split_long(sentence)]

    # Respect the overall length cap (always keep at least one chunk).
    capped, total = [], 0
    for chunk in chunks:
        if capped and total + len(chunk) > MAX_SPEECH_CHARS:
            break
        capped.append(chunk)
        total += len(chunk)
    return capped


# ==========================================
# API
# ==========================================

app = FastAPI(title="Arabic TTS")


class PrepareRequest(BaseModel):
    text: str
    language: Optional[str] = None  # "ar", "en", or None to auto-detect


class SpeakRequest(BaseModel):
    text: str
    language: Optional[str] = None  # "ar", "en", or None to auto-detect
    clean: bool = True              # False when the text came from /prepare


@app.get("/health")
def health():
    return {"status": "ok", "device": device, "sample_rate": model.sr}


@app.post("/prepare")
def prepare(req: PrepareRequest):
    """Clean and split an answer so the client can request one sentence at a time."""
    text, lang = normalize_for_speech(req.text, req.language)
    return {"language": lang, "sentences": split_sentences(text)}


@app.post("/speak")
def speak(req: SpeakRequest):
    if req.clean:
        text, lang = normalize_for_speech(req.text, req.language)
    else:
        text = req.text.strip()
        lang = (req.language or detect_language(text)).lower()
    if lang not in model.get_supported_languages():
        raise HTTPException(status_code=400, detail=f"Unsupported language '{lang}'.")

    sentences = split_sentences(text)
    if not sentences:
        return Response(status_code=204)

    start = time.perf_counter()
    silence = np.zeros(int(SILENCE_BETWEEN_SECONDS * model.sr), dtype=np.float32)
    parts = []

    try:
        with _lock:
            for sentence in sentences:
                wav = model.generate(
                    sentence,
                    language_id=lang,
                    exaggeration=EXAGGERATION,
                    cfg_weight=CFG_WEIGHT,
                    temperature=TEMPERATURE,
                    repetition_penalty=REPETITION_PENALTY,
                    min_p=MIN_P,
                )
                parts.append(wav.squeeze(0).cpu().numpy().astype(np.float32))
                parts.append(silence)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Speech generation failed: {e}")

    # Keep the trailing silence: when the client plays parts back to back,
    # a slightly early switch then cuts silence instead of speech.
    audio = np.concatenate(parts)
    buffer = io.BytesIO()
    sf.write(buffer, audio, model.sr, format="WAV", subtype="PCM_16")

    elapsed = time.perf_counter() - start
    duration = len(audio) / model.sr
    print(f"[tts] {lang} | {len(sentences)} sentence(s) | {duration:.1f}s audio in {elapsed:.2f}s")

    return Response(
        content=buffer.getvalue(),
        media_type="audio/wav",
        headers={
            "X-Audio-Duration": f"{duration:.2f}",
            "X-Elapsed": f"{elapsed:.2f}",
            "X-Sentences": str(len(sentences)),
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
