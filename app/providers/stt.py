"""Speech-to-text: transcribe(audio) -> Transcript. Sarvam saaras:v4 (auto-detect) first, Groq Whisper as fallback.

confidence is 0..1 when the provider gives one (Whisper: mean segment log-prob); Sarvam gives
only a language-ID probability, so a low value there is used as the unclear-audio signal.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from app import config
from app.providers.speech_lang import name_for

load_dotenv(config.ROOT / ".env")


@dataclass
class Transcript:
    text: str
    language: str | None          # "Hindi", "English", ...
    confidence: float | None
    provider: str
    latency_s: float
    audio_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def low_confidence(self) -> bool:
        return not self.text.strip() or (self.confidence is not None and self.confidence < config.STT_MIN_CONFIDENCE)

    def for_agent(self) -> str:
        """What the agent sees: unclear audio is flagged so it re-asks instead of guessing."""
        return f"[low-confidence transcript] {self.text}".strip() if self.low_confidence else self.text


class STTFailed(RuntimeError):
    pass


def _key(name: str) -> str:
    return (os.getenv(name) or "").strip().strip('"').strip("'")


def _sarvam(audio: bytes, filename: str, mime: str, call_language: str = "Hindi") -> tuple[str, str | None, float | None]:
    """Sarvam saaras:v4 with language_code="unknown": returns the text in the spoken language's own script,
    Sarvam's language guess and its confidence. No keyterm list (it pushed short Hindi into English).
    The reply language is decided from this in code (agent.resolve_language), never by the tag alone."""
    key = _key("SARVAM_API_KEY")
    if not key:
        raise STTFailed("no SARVAM_API_KEY")
    r = httpx.post("https://api.sarvam.ai/speech-to-text", headers={"api-subscription-key": key}, timeout=30,
                   files={"file": (filename, audio, mime)},
                   data=_sarvam_params(call_language))
    r.raise_for_status()
    d = r.json()
    return d.get("transcript", "").strip(), name_for(d.get("language_code")), d.get("language_probability")


def _sarvam_params(call_language: str = "Hindi") -> dict:
    """Auto-detect: the same request whatever the call language (call_language is not used)."""
    return {"model": config.SARVAM_STT_MODEL, "language_code": config.SARVAM_STT_LANGUAGE}


def _whisper(audio: bytes, filename: str, mime: str, call_language: str = "Hindi") -> tuple[str, str | None, float | None]:
    key = _key("GROQ_API_KEY")
    if not key:
        raise STTFailed("no GROQ_API_KEY")
    c = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key, timeout=30, max_retries=0)
    r = c.audio.transcriptions.create(model=config.WHISPER_MODEL, file=(filename, audio, mime),
                                      response_format="verbose_json", prompt=config.STT_VOCAB)
    segs = getattr(r, "segments", None) or []
    lps = [s["avg_logprob"] if isinstance(s, dict) else s.avg_logprob for s in segs]
    conf = math.exp(sum(lps) / len(lps)) if lps else None
    lang = name_for(getattr(r, "language", None))
    if lang not in config.allowed_languages():   # Whisper guessed a language we cannot speak: treat as unclear
        conf = 0.0
    return r.text.strip(), lang, conf


_PROVIDERS = {"sarvam": _sarvam, "groq_whisper": _whisper}


def transcribe(audio: bytes, filename: str = "speech.wav", mime: str = "audio/wav",
               audio_seconds: float = 0.0, call_language: str = "Hindi") -> Transcript:
    errors = []
    for name in config.STT_PROVIDERS:
        t0 = time.monotonic()
        try:
            text, lang, conf = _PROVIDERS[name](audio, filename, mime, call_language)
            return Transcript(text, lang, conf, name, round(time.monotonic() - t0, 2), audio_seconds, errors)
        except Exception as e:  # noqa: BLE001 - next provider
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:160]}")
    raise STTFailed("; ".join(errors))
