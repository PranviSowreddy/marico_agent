"""Per-call cost meter: real token, audio-second and character counts x configured rates."""
from __future__ import annotations

from dataclasses import dataclass

from app import config


@dataclass
class CallCost:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stt_seconds: float = 0.0
    tts_chars: int = 0
    llm_usd: float | None = None      # exact, per model actually used (set from Agent.usage)

    def breakdown(self) -> dict:
        llm = (self.llm_usd if self.llm_usd is not None else
               (self.prompt_tokens * config.LLM_USD_PER_M_INPUT
                + self.completion_tokens * config.LLM_USD_PER_M_OUTPUT) / 1e6) * config.USD_INR
        stt = self.stt_seconds / 60 * config.STT_INR_PER_MIN
        tts = self.tts_chars / 1000 * config.TTS_INR_PER_1K_CHARS
        return {"llm_inr": round(llm, 3), "stt_inr": round(stt, 3), "tts_inr": round(tts, 3),
                "total_inr": round(llm + stt + tts, 2),
                "tokens": self.prompt_tokens + self.completion_tokens,
                "stt_seconds": round(self.stt_seconds, 1), "tts_chars": self.tts_chars,
                "human_reference_inr": config.HUMAN_TELECALLER_INR_PER_CALL}
