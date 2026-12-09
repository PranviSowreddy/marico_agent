"""Text-to-speech: speak(text, language) -> Speech. Sarvam Bulbul first, edge-tts as fallback."""
from __future__ import annotations

import asyncio
import base64
import os
import time
from dataclasses import dataclass, field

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
    r = httpx.post("https://api.sarvam.ai/text-to-speech", headers={"api-subscription-key": key}, timeout=30,
                   json={"text": text, "target_language_code": CODES.get(language, "hi-IN"),
                         "speaker": config.SARVAM_TTS_SPEAKER, "model": config.SARVAM_TTS_MODEL})
    r.raise_for_status()
    return base64.b64decode(r.json()["audios"][0]), "audio/wav"


def _edge(text: str, language: str) -> tuple[bytes, str]:
    import edge_tts

    async def run() -> bytes:
        out = b""
        async for chunk in edge_tts.Communicate(text, config.EDGE_VOICES.get(language, "en-IN-NeerjaNeural")).stream():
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


def speak(text: str, language: str = "Hindi") -> Speech:
    errors = []
    for name in config.TTS_PROVIDERS:
        t0 = time.monotonic()
        try:
            audio, mime = _PROVIDERS[name](text, language)
            return Speech(audio, mime, name, round(time.monotonic() - t0, 2), len(text), errors)
        except Exception as e:  # noqa: BLE001 - next provider
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:160]}")
    raise TTSFailed("; ".join(errors))
