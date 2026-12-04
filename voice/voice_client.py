"""
Thin HTTP client for the local STT and TTS services (used by app.py in the p1 env).
"""

import io
import queue
import re
import threading
import time
import wave
from typing import Callable, Optional

import httpx

from config import STT_URL, TTS_URL


class VoiceServiceError(RuntimeError):
    """Raised when a voice service is offline or returns an error."""


_NOT_RUNNING = (
    "{name} service is not running ({url}). "
    "Start the app with start_all.ps1, which also starts the voice services."
)


def _is_up(base_url: str) -> bool:
    try:
        return httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


def stt_health() -> bool:
    return _is_up(STT_URL)


def tts_health() -> bool:
    return _is_up(TTS_URL)


def _error_detail(response: httpx.Response) -> str:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


def transcribe(audio_bytes: bytes, language: str = "ar") -> str:
    """Send recorded audio to the STT service and return the recognized text."""
    try:
        response = httpx.post(
            f"{STT_URL}/transcribe",
            params={"language": language},
            content=audio_bytes,
            headers={"Content-Type": "application/octet-stream"},
            timeout=60.0,
        )
    except httpx.ConnectError:
        raise VoiceServiceError(_NOT_RUNNING.format(name="Speech-to-text", url=STT_URL))
    except httpx.HTTPError as e:
        raise VoiceServiceError(f"Speech-to-text service error at {STT_URL} ({e}).")

    if response.status_code != 200:
        raise VoiceServiceError(f"Speech-to-text failed: {_error_detail(response)}")
    return response.json().get("text", "").strip()


def prepare(text: str, language: str | None = None) -> tuple[list[str], str]:
    """Clean an answer for speech and split it into sentences: (sentences, language)."""
    try:
        response = httpx.post(
            f"{TTS_URL}/prepare",
            json={"text": text, "language": language},
            timeout=10.0,
        )
    except httpx.ConnectError:
        raise VoiceServiceError(_NOT_RUNNING.format(name="Text-to-speech", url=TTS_URL))
    except httpx.HTTPError as e:
        raise VoiceServiceError(f"Text-to-speech service error at {TTS_URL} ({e}).")

    if response.status_code != 200:
        raise VoiceServiceError(f"Text-to-speech failed: {_error_detail(response)}")
    data = response.json()
    return data["sentences"], data["language"]


def speak(text: str, language: str | None = None, clean: bool = True) -> bytes | None:
    """Return WAV bytes for the text, or None if nothing speakable was left after cleaning.

    Pass clean=False for sentences that already came from prepare().
    """
    try:
        response = httpx.post(
            f"{TTS_URL}/speak",
            json={"text": text, "language": language, "clean": clean},
            timeout=180.0,
        )
    except httpx.ConnectError:
        raise VoiceServiceError(_NOT_RUNNING.format(name="Text-to-speech", url=TTS_URL))
    except httpx.HTTPError as e:
        raise VoiceServiceError(f"Text-to-speech service error at {TTS_URL} ({e}).")

    if response.status_code == 204:
        return None
    if response.status_code != 200:
        raise VoiceServiceError(f"Text-to-speech failed: {_error_detail(response)}")
    return response.content


# ============================================================
# Gap-free streaming: parts grow as fast as generation allows
# ============================================================
MIN_CLAUSE_CHARS = 25  # shorter fragments sound unnatural on their own
_CLAUSE_SPLIT = re.compile(r"(?<=[،,;:])\s+")


def _split_clauses(sentence: str) -> list[str]:
    """Split a sentence at commas/semicolons/colons, merging short fragments."""
    pieces: list[str] = []
    for clause in _CLAUSE_SPLIT.split(sentence):
        clause = clause.strip()
        if not clause:
            continue
        if pieces and len(pieces[-1]) < MIN_CLAUSE_CHARS:
            pieces[-1] = f"{pieces[-1]} {clause}"
        else:
            pieces.append(clause)
    if len(pieces) > 1 and len(pieces[-1]) < MIN_CLAUSE_CHARS:
        tail = pieces.pop()
        pieces[-1] = f"{pieces[-1]} {tail}"
    return pieces or [sentence]


def _join_units(units: list[tuple[str, int]]) -> str:
    """Clauses of one sentence are joined with spaces (spoken in one breath),
    different sentences with newlines (the TTS service splits there)."""
    text, prev = "", None
    for clause, sentence_idx in units:
        if prev is None:
            text = clause
        else:
            text += (" " if sentence_idx == prev else "\n") + clause
        prev = sentence_idx
    return text


def start_speech_stream(
    sentences: list[str],
    language: str | None = None,
    switch_margin: float = 0.3,
    safety: float = 0.8,
    speak_fn: Optional[Callable[[str], bytes | None]] = None,
) -> tuple[queue.Queue, threading.Event]:
    """Generate speech in a background thread, in parts sized to arrive on time.

    Sentences are scheduled in clauses (split at commas). The first part is a
    single clause, so the voice starts quickly. Each next part takes as many
    clauses as can be generated before the audio already produced finishes
    playing, using the generation speed measured on the previous parts. The
    GPU never waits for playback, so the time ahead builds up and the parts
    keep growing without gaps.

    Returns (queue, stop). The queue yields ("audio", wav, start_at) where
    start_at is the time.monotonic() at which to start playing it, then
    ("error", VoiceServiceError) if something failed, and always ("done",)
    last. Set stop to abandon the remaining parts.
    """
    speak_fn = speak_fn or (lambda part: speak(part, language, clean=False))
    out: queue.Queue = queue.Queue()
    stop = threading.Event()

    units = [(c, n) for n, s in enumerate(sentences) for c in _split_clauses(s)]

    def worker() -> None:
        audio_end = 0.0      # when all audio produced so far will have finished
        sec_per_char = None  # measured generation time per character
        i = 0
        try:
            while i < len(units) and not stop.is_set():
                j, chars = i + 1, len(units[i][0])
                if sec_per_char is not None:
                    budget = (audio_end - time.monotonic()) * safety
                    while j < len(units) and (chars + len(units[j][0])) * sec_per_char <= budget:
                        chars += len(units[j][0])
                        j += 1
                part = _join_units(units[i:j])
                i = j

                started = time.monotonic()
                wav = speak_fn(part)
                ready = time.monotonic()
                rate = (ready - started) / max(len(part), 1)
                sec_per_char = rate if sec_per_char is None else 0.5 * sec_per_char + 0.5 * rate

                if not wav:
                    continue
                start_at = max(audio_end, ready)
                audio_end = start_at + wav_duration(wav) + switch_margin
                out.put(("audio", wav, start_at))
        except VoiceServiceError as e:
            out.put(("error", e))
        except Exception as e:  # never leave the player waiting forever
            out.put(("error", VoiceServiceError(f"Text-to-speech failed: {e}")))
        finally:
            out.put(("done",))

    threading.Thread(target=worker, daemon=True, name="tts-stream").start()
    return out, stop


# ============================================================
# WAV helpers (all parts come from the same service: same format)
# ============================================================
def wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getnframes() / w.getframerate()


def concat_wavs(parts: list[bytes]) -> bytes:
    """Join WAV parts into one file (for replaying the whole answer)."""
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        for i, part in enumerate(parts):
            with wave.open(io.BytesIO(part)) as reader:
                if i == 0:
                    writer.setparams(reader.getparams())
                writer.writeframes(reader.readframes(reader.getnframes()))
    return out.getvalue()
