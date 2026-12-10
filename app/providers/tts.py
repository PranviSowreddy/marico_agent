"""Text-to-speech: speak(text, language) -> Speech. Sarvam Bulbul first, edge-tts as fallback."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import load_dotenv

from app import config
from app.providers.speech_lang import CODES

load_dotenv(config.ROOT / ".env")


@dataclass
class Speech:
    audio: bytes
    mime: str
    provider: str
    latency_s: float
    characters: int
    errors: list[str] = field(default_factory=list)


class TTSFailed(RuntimeError):
    pass


def _sarvam(text: str, language: str) -> tuple[bytes, str]:
    key = (os.getenv("SARVAM_API_KEY") or "").strip().strip('"').strip("'")
    if not key:
        raise TTSFailed("no SARVAM_API_KEY")
    code = CODES.get(language, "hi-IN")
    if language == "Assamese":
        # Sarvam has no Assamese voice (400, tested 10 Dec): read it with the Bengali voice (same script);
        # ৰ/ৱ, which Bengali lacks, become র/ব (same sounds).
        text, code = text.replace("\u09F0", "\u09B0").replace("\u09F1", "\u09AC"), "bn-IN"
    r = httpx.post("https://api.sarvam.ai/text-to-speech", headers={"api-subscription-key": key}, timeout=30,
                   json={"text": text, "target_language_code": code,
                         "speaker": config.SARVAM_TTS_SPEAKER, "model": config.SARVAM_TTS_MODEL})
    r.raise_for_status()
    return base64.b64decode(r.json()["audios"][0]), "audio/wav"


def _edge(text: str, language: str) -> tuple[bytes, str]:
    import edge_tts
    if language not in config.EDGE_VOICES:
        raise TTSFailed(f"edge-tts has no {language} voice")   # never read Odia/Punjabi in an English voice

    async def run() -> bytes:
        out = b""
        async for chunk in edge_tts.Communicate(text, config.EDGE_VOICES[language]).stream():
            if chunk["type"] == "audio":
                out += chunk["data"]
        return out
    try:
        asyncio.get_running_loop()
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(1) as ex:   # called from inside an event loop
            data = ex.submit(asyncio.run, run()).result()
    except RuntimeError:
        data = asyncio.run(run())
    if not data:
        raise TTSFailed("edge-tts returned no audio")
    return data, "audio/mpeg"


_PROVIDERS = {"sarvam": _sarvam, "edge": _edge}


_CACHE: dict[tuple[str, str], Speech] = {}   # greeting, "please repeat", closings recur on every call


def _disk_path(text: str, language: str, ext: str = "wav") -> Path:
    h = hashlib.sha1(f"{config.SARVAM_TTS_MODEL}:{config.SARVAM_TTS_SPEAKER}:{language}:{text}".encode()).hexdigest()
    return config.TTS_CACHE_DIR / f"{h}.{ext}"


def _disk_get(text: str, language: str) -> Speech | None:
    if not config.TTS_DISK_CACHE or _PROVIDERS.get("sarvam") is not _sarvam:
        return None
    for ext, mime in (("wav", "audio/wav"), ("mp3", "audio/mpeg")):
        p = _disk_path(text, language, ext)
        if p.exists():
            return Speech(p.read_bytes(), mime, "disk (cached)", 0.0, 0)
    return None


def _disk_put(text: str, language: str, sp: Speech) -> None:
    if not config.TTS_DISK_CACHE or _PROVIDERS.get("sarvam") is not _sarvam:
        return
    ext = "mp3" if "mpeg" in sp.mime else "wav"
    config.TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _disk_path(text, language, ext).write_bytes(sp.audio)


def speak(text: str, language: str = "Hindi") -> Speech:
    key = (text, language)
    if key in _CACHE:
        c = _CACHE[key]
        return Speech(c.audio, c.mime, c.provider + " (cached)", 0.0, 0)   # 0 chars: nothing billed
    if (disk := _disk_get(text, language)) is not None:
        if len(_CACHE) < 500:
            _CACHE[key] = disk
        return disk
    sp = _speak(text, language)
    if len(_CACHE) < 500:
        _CACHE[key] = sp
    _disk_put(text, language, sp)
    return sp


def _speak(text: str, language: str) -> Speech:
    errors = []
    for name in config.TTS_PROVIDERS:
        t0 = time.monotonic()
        try:
            audio, mime = _PROVIDERS[name](text, language)
            return Speech(audio, mime, name, round(time.monotonic() - t0, 2), len(text), errors)
        except Exception as e:  # noqa: BLE001 - next provider
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:160]}")
    raise TTSFailed("; ".join(errors))
