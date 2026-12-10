"""Speech-to-text: transcribe(audio) -> Transcript. Sarvam first, Groq Whisper as fallback.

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


_INDIC_BLOCKS = [(0x0980, 0x09FF), (0x0A00, 0x0A7F), (0x0A80, 0x0AFF), (0x0B00, 0x0B7F), (0x0B80, 0x0BFF),
                 (0x0C00, 0x0C7F), (0x0C80, 0x0CFF), (0x0D00, 0x0D7F)]


def to_devanagari(text: str) -> str:
    """Indian scripts share one parallel Unicode layout, so a Gujarati/Kannada/Bengali... letter maps to
    the Devanagari letter at the same offset: "Yes બોલો" -> "Yes बोलो", "ಹಾಂ ಕರ್ದೋ" -> "हां कर्दो"."""
    out = []
    for ch in text:
        c = ord(ch)
        for lo, hi in _INDIC_BLOCKS:
            if lo <= c <= hi:
                d = 0x0900 + (c - lo)
                ch = chr(d) if 0x0900 <= d <= 0x097F else ch
                break
        out.append(ch)
    return "".join(out)


def _script_language(text: str, call_language: str = "Hindi") -> str | None:
    """Language from the transcript's script (Devanagari -> Hindi/Marathi, Latin -> English). The STT tag is not
    trusted: in auto mode it labelled Hindi as Kannada/Bengali."""
    import re
    dev = len(re.findall(r"[\u0900-\u097F]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    if not dev + lat:
        return None
    if dev >= lat:
        return "Marathi" if call_language == "Marathi" and "Marathi" in config.allowed_languages() else "Hindi"
    return "English"


def _sarvam(audio: bytes, filename: str, mime: str, call_language: str = "Hindi") -> tuple[str, str | None, float | None]:
    key = _key("SARVAM_API_KEY")
    if not key:
        raise STTFailed("no SARVAM_API_KEY")
    r = httpx.post("https://api.sarvam.ai/speech-to-text", headers={"api-subscription-key": key}, timeout=30,
                   files={"file": (filename, audio, mime)},
                   data=_sarvam_params(call_language))
    r.raise_for_status()
    d = r.json()
    text = to_devanagari(d.get("transcript", ""))   # STT still slips into other scripts sometimes
    return text, _script_language(text, call_language), d.get("language_probability")


def _sarvam_params(call_language: str) -> dict:
    """Fixed to the call's language; Hindi calls use code-mixed mode, which writes Hindi in Devanagari and
    English in English (tested 9 Dec), so the output can only be Hindi or English."""
    from app.providers.speech_lang import CODES
    if call_language == "Hindi":
        return {"model": config.SARVAM_STT_MODEL, "language_code": "hi-IN", "mode": "codemix"}
    return {"model": config.SARVAM_STT_MODEL, "language_code": CODES.get(call_language, "en-IN")}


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
    if lang not in config.allowed_languages():   # Whisper guessed another language: treat as unclear
        conf = 0.0
    text = to_devanagari(r.text.strip())
    return text, _script_language(text, call_language) or lang, conf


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
