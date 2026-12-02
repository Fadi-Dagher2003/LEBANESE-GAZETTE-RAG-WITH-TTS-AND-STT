"""
Thin HTTP client for the local STT and TTS services (used by app.py in the p1 env).
"""

import io
import wave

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
