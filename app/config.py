"""Central settings. Business thresholds live here so they can be tuned without touching logic."""
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Marico_Synthetic_Data.xlsx"
OMS_DB_PATH = ROOT / "oms.sqlite3"

# Every Purchase_History row satisfies Order_Date + Days_Since_Last_Order = 2026-11-20,
# which is also the inventory snapshot date. We treat it as "today" for the simulation.
TODAY = date(2026, 11, 20)

# A SKU is "due" once this fraction of the retailer's usual purchase cycle has passed.
# 1.0 = "their usual cycle is up". (Data quirk: cycles are short relative to days since last
# order, so ~70% of retailer-SKU pairs are past it anyway; see data.audit().)
DUE_THRESHOLD = 1.0

# Right-size, not up-size: the suggested basket may not exceed typical order value x this.
ORDER_VALUE_CAP_MULTIPLIER = 1.2

# Trend adjustment (last order / previous order) is clipped to this band.
TREND_MIN, TREND_MAX = 0.8, 1.25

# How many due SKUs to put in the agent's context card (most overdue first).
MAX_RECOMMENDATIONS = 3

# Daily calling capacity: the top-priority retailers are called today, the rest later this week.
CALLS_PER_DAY = 30

# Small trial quantity for a first-time cross-sell SKU.
CROSS_SELL_TRIAL_UNITS = 3

# Cap on due_ratio when ranking whom to call (see data audit: cycles vs days-since mismatch).
URGENCY_CAP = 2.0

# ----------------------------------------------------------------------------- LLM providers
# Tried in order; on an error/429/timeout the next one is used. All three speak the OpenAI
# chat-completions format, so one client handles them. Keys are read from .env.
LLM_PROVIDERS = [
    # Default for the demo (9 Dec): Claude Haiku 5.5 via OpenRouter. gpt-oss-120b stays as the first fallback.
    {"name": "haiku", "base_url": "https://openrouter.ai/api/v1",
     "key_env": "OPENROUTER_API_KEY", "model": "anthropic/claude-haiku-5.5", "extra_body": {}},
    {"name": "openrouter", "base_url": "https://openrouter.ai/api/v1",
     "key_env": "OPENROUTER_API_KEY", "model": "openai/gpt-oss-120b",
     "extra_body": {"reasoning": {"effort": "low"},
                    # Tested 8-9 Dec: Crusoe and Together ignored tool results; Cerebras wrote tool
                    # calls as text after tool results (6/6). Baseten and DeepInfra: 6/6 clean.
                    "provider": {"order": ["baseten", "deepinfra"], "allow_fallbacks": False}}},
    {"name": "groq", "base_url": "https://api.groq.com/openai/v1",
     "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b",
     "extra_body": {"reasoning_effort": "low"}},
    {"name": "gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
     "key_env": "GEMINI_API_KEY", "model": "gemini-3.5-flash-lite", "extra_body": {}},
    {"name": "gemini_flash", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
     "key_env": "GEMINI_API_KEY", "model": "gemini-3.5-flash", "extra_body": {}, "harness_only": True},
    # Simulated retailer in the harness: cheap, no free-tier rate limits (9 Dec decision).
    {"name": "openrouter_small", "base_url": "https://openrouter.ai/api/v1",
     "key_env": "OPENROUTER_API_KEY", "model": "openai/gpt-oss-20b", "extra_body": {"reasoning": {"effort": "low"}},
     "harness_only": True},
    # Separate Groq quota from gpt-oss-120b, so the simulated retailer never starves the agent's fallback.
    {"name": "groq_small", "base_url": "https://api.groq.com/openai/v1",
     "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-20b",
     "extra_body": {"reasoning_effort": "low"}, "harness_only": True},
]
# The simulated retailer in the scenario harness (M3): free providers only. Gemini's free tier ran out
# on 9 Dec (Flash: 20 requests/day; Flash Lite: 500/day), so Groq gpt-oss-20b goes first, one call at a time.
HARNESS_RETAILER_PROVIDERS = "haiku,openrouter_small,groq"   # gpt-oss-20b glued replies and hung up mid-call (9 Dec)

LLM_TIMEOUT_S = 30
LLM_TEMPERATURE = 0.3
MAX_TOOL_ROUNDS = 5  # tool-call rounds allowed per retailer turn before forcing a reply

# ----------------------------------------------------------------------------- speech (M4)
STT_PROVIDERS = ["sarvam", "groq_whisper"]        # tried in order
TTS_PROVIDERS = ["sarvam", "edge"]
SARVAM_STT_MODEL = "saaras:v4"
SARVAM_STT_LANGUAGE = "unknown"                 # auto-detect: code decides the reply language (agent.resolve_language)
SARVAM_TTS_MODEL = "bulbul:v3"
SARVAM_TTS_SPEAKER = "priya"                       # female voice for Asha (alternatives: kavya, simran)
WHISPER_MODEL = "whisper-large-v3-turbo"
EDGE_VOICES = {"Hindi": "hi-IN-SwaraNeural", "English": "en-IN-NeerjaNeural",
               "Tamil": "ta-IN-PallaviNeural", "Telugu": "te-IN-ShrutiNeural",
               "Kannada": "kn-IN-SapnaNeural", "Malayalam": "ml-IN-SobhanaNeural",
               "Bengali": "bn-IN-TanishaaNeural", "Gujarati": "gu-IN-DhwaniNeural",
               "Marathi": "mr-IN-AarohiNeural"}   # no edge voice for Odia/Punjabi
# Below this, a transcript is flagged "[low-confidence transcript]" and the agent must re-ask.
STT_MIN_CONFIDENCE = 0.45
# Below this the reply language never switches (a Marathi "हो बोलो" came back as Gujarati at 0.65).
SWITCH_MIN_CONFIDENCE = 0.8
# Brand names primed into Whisper (Sarvam: fuzzy SKU search catches misspellings instead).
STT_VOCAB = "Marico, Parachute, Saffola, Saffola Gold, Saffola Oats, Livon, Set Wet, Nihar, Asha"

# ----------------------------------------------------------------------------- cost meter (M4)
# LLM: OpenRouter list price for openai/gpt-oss-120b (checked 8 Dec 2026). Speech rates are
# ASSUMPTIONS to verify on sarvam.ai/pricing before quoting them; the UI labels cost as "est.".
USD_INR = 85.0
LLM_USD_PER_M_INPUT = 0.09            # default (gpt-oss-120b) when a model is not in the table below
LLM_USD_PER_M_OUTPUT = 0.36
LLM_PRICES_USD_PER_M = {              # (input, output), OpenRouter list prices checked 9 Dec 2026
    "openai/gpt-oss-120b": (0.09, 0.36), "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "openai/gpt-oss-20b": (0.0, 0.0), "gemini-3.5-flash-lite": (0.0, 0.0),   # free tiers
}
STT_INR_PER_MIN = 0.50            # Sarvam STT Rs 30 per audio hour (verified 7 Dec 2026)
TTS_INR_PER_1K_CHARS = 3.00       # Sarvam Bulbul v3 Rs 30 per 10K characters (v2 was Rs 15; we run v3)
# ASSUMPTION: Rs 20k salary x 1.5 overhead = Rs 30k/month / ~1,900 calls a month = about Rs 15 per call.
HUMAN_TELECALLER_INR_PER_CALL = 15.0

# Languages the agent speaks. Hindi and English are built in; any other language is ON as soon as its
# line file exists (data/<language>_lines.json, e.g. data/tamil_lines.json): greeting, read-back, fixed
# lines and yes/no/number words come from that file. Without the file the language gets the polite
# human-callback handoff, and retailers who prefer it are called in English.
ENABLED_LANGUAGES = ("hi", "en", "mr", "te", "ta", "kn", "ml", "gu", "bn", "as", "od", "pa")
_LANGUAGE_BY_CODE = {"hi": "Hindi", "en": "English", "mr": "Marathi", "te": "Telugu", "ta": "Tamil",
                     "kn": "Kannada", "ml": "Malayalam", "gu": "Gujarati", "bn": "Bengali", "as": "Assamese", "od": "Odia",
                     "pa": "Punjabi"}
BUILT_IN_LANGUAGES = ("Hindi", "English")


def line_file(language: str):
    return ROOT / "data" / f"{language.lower()}_lines.json"


def allowed_languages() -> tuple[str, ...]:
    out = []
    for c in ENABLED_LANGUAGES:
        name = _LANGUAGE_BY_CODE.get(c)
        if name and (name in BUILT_IN_LANGUAGES or line_file(name).exists()):
            out.append(name)
    return tuple(out)


ALLOWED_LANGUAGES = allowed_languages()

# ----------------------------------------------------------------------------- feature flags (9 Dec extras)
WHATSAPP_PREVIEW = True     # mock WhatsApp confirmation after an order (outbox record, never sent)
MENTION_MARGIN = True      # Asha mentions the margin per pack once, on the first due-product suggestion
