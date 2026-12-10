"""Which language did the retailer just speak? Decided in code, then given to the LLM.

In voice mode the STT language code is used (M4). For typed/transcribed text this is a cheap
heuristic: the script decides for Indic scripts; Roman-script text counts as Hindi
(Hinglish) when it contains common Hindi words, otherwise English.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from app import config


@lru_cache(maxsize=1)
def marathi_bundle() -> dict:
    """Load Marathi templates and lexicons from data/marathi_lines.json (no invented translations)."""
    return json.loads((config.ROOT / "data" / "marathi_lines.json").read_text(encoding="utf-8"))


def marathi_lines() -> dict:
    return marathi_bundle()["lines"]


def _mr_roman_words() -> set[str]:
    b = marathi_bundle()
    words = set()
    for w in [*b["yes_words"], *b["no_words"], *b["number_words"].keys()]:
        for tok in re.findall(r"[a-zA-Z]+", w.lower()):
            if tok not in HINGLISH:
                words.add(tok)
    return words | {"aahe", "mala", "tumhi", "pathva", "hava", "kitti", "marathit", "marathi"}

_SCRIPTS = [  # (unicode range, language, languages that share the script)
    (r"[ऀ-ॿ]", "Hindi", {"Hindi", "Marathi"}),
    (r"[ঀ-৿]", "Bengali", {"Bengali", "Assamese"}),
    (r"[઀-૿]", "Gujarati", {"Gujarati"}),
    (r"[଀-୿]", "Odia", {"Odia"}),
    (r"[஀-௿]", "Tamil", {"Tamil"}),
    (r"[ఀ-౿]", "Telugu", {"Telugu"}),
    (r"[ಀ-೿]", "Kannada", {"Kannada"}),
    (r"[ഀ-ൿ]", "Malayalam", {"Malayalam"}),
]

# Frequent Hinglish words that are not English words.
HINGLISH = set("""hai hain nahi nahin nhi haan haa ji mujhe humko hume chahiye chaiye bhej bhejo bhejna karo kar
karna kijiye dijiye aap aapka aapke kya bhai bhaiya theek thik wala wali waala kitna kitne abhi bas aur mein
yeh ye woh wo toh hoon hu bol bolo boliye raha rahi rahe kal subah shaam baje dukan dukaan maal paisa paise
lena lelo dena achha accha acha matlab samjha samjhe pehle pichli pichhle zyada jyada thoda kam ek teen
chaar paanch das bees pachas sau le lo lijiye lijie dijie bhejiye bhejdo rakh rakho rakhiye chahie hoga
hogi tha thi gaya gayi diya liya wala nikal ruko rukiye haanji""".split())


def allowed(lang: str | None) -> str:
    """Map any language to one the prototype speaks."""
    if lang in config.allowed_languages():
        return lang
    return "Hindi" if lang == "Marathi" else "English"   # Devanagari text reads fine in Hindi


def detect(text: str, preferred: str = "Hindi", current: str | None = None) -> str:
    return allowed(_detect(text, preferred, current))


def _detect(text: str, preferred: str = "Hindi", current: str | None = None) -> str:
    """current: language of the conversation so far; kept when the text is too short to tell."""
    t = text or ""
    for pattern, lang, family in _SCRIPTS:
        if re.search(pattern, t):
            return preferred if preferred in family else lang
    words = re.findall(r"[a-zA-Z]+", t.lower())
    hits = sum(w in HINGLISH for w in words)
    if not hits and len(words) <= 2:   # "ok", "yes", "Parachute": too short to tell
        return current or preferred
    return "Hindi" if hits >= 2 or (hits == 1 and len(words) <= 4) else "English"


def mismatch(text: str, lang: str) -> bool:
    """True if a reply is clearly in the wrong script: Devanagari in an English reply, or a Hindi
    reply written mostly in Latin letters (brand names alone do not count)."""
    dev = len(re.findall(r"[\u0900-\u097F]", text or ""))
    lat = len(re.findall(r"[A-Za-z]", text or ""))
    if lang == "English" and dev >= 3:
        return dev > 0.15 * (dev + lat)            # even "और कुछ?" is wrong in an English call
    if dev + lat < 12:
        return False
    if lang in ("Hindi", "Marathi"):
        return dev < 0.35 * (dev + lat)
    return False


_ASK_ENGLISH = re.compile(r"\b(in english|english (mein|me|main|please)|talk english|speak english|angrezi|"
                          r"angreji)\b|अंग्रेज़ी|अंग्रेजी|इंग्लिश में", re.I)
_ASK_HINDI = re.compile(r"\b(in hindi|hindi (mein|me|main|please)|talk hindi|speak hindi)\b|हिंदी में|हिन्दी में", re.I)


_OTHER_LANGS = {"telugu": "Telugu", "tamil": "Tamil", "kannada": "Kannada", "bengali": "Bengali",
                "bangla": "Bengali", "marathi": "Marathi", "gujarati": "Gujarati", "malayalam": "Malayalam",
                "odia": "Odia", "oriya": "Odia", "punjabi": "Punjabi", "assamese": "Assamese",
                "तेलुगु": "Telugu", "तमिल": "Tamil", "कन्नड़": "Kannada", "कन्नड": "Kannada", "बंगाली": "Bengali",
                "बांग्ला": "Bengali", "मराठी": "Marathi", "गुजराती": "Gujarati", "मलयालम": "Malayalam",
                "ओड़िया": "Odia", "उड़िया": "Odia", "पंजाबी": "Punjabi", "असमिया": "Assamese"}
_LANG_CUE = re.compile(r"\b(in|mein|me|main|speak|talk|baat|bolo|bol|boliye|bolna|aati|aata|know|please|language|"
                       r"bhasha|matladandi|matladu|matladatha|cheppandi|pesunga|pesu|sollunga|maataadi|katha|"
                       r"bolaycha|bolava)\b|में|मे|बात|बोल|आती|आता|भाषा", re.I)


def requested_unsupported(text: str) -> str | None:
    """A language the prototype cannot speak, asked for or spoken directly ("Telugulo matladandi",
    "Tamil mein baat karo", or non-Devanagari Indic script). Returns its name, or None."""
    t = (text or "").lower()
    enabled = set(config.allowed_languages())
    for word, lang in _OTHER_LANGS.items():
        if lang not in enabled and word in t and (_LANG_CUE.search(t) or len(t.split()) <= 3):
            return lang
    for pattern, lang, _ in _SCRIPTS[1:]:  # skip Devanagari (shared with Hindi/Marathi)
        if lang not in enabled and re.search(pattern, text or ""):
            return lang
    return None


def _wants_marathi(text: str) -> bool:
    if "Marathi" not in config.allowed_languages():
        return False
    t = (text or "").lower()
    return any(p.lower() in t for p in marathi_bundle()["switch_to_marathi_phrases"])


def reply_language(text: str, current: str, call_language: str) -> str:
    """Language for the next reply. Switch only on an explicit request or a clear full sentence;
    short replies ("ok", "haan", "yes") and STT language tags never switch it."""
    t = text or ""
    if _ASK_ENGLISH.search(t):
        return "English"
    if _ASK_HINDI.search(t):
        return "Hindi"
    if _wants_marathi(t):
        return "Marathi"
    dev_words = len(re.findall(r"[\u0900-\u097F]+", t))
    latin = re.findall(r"[a-zA-Z]+", t.lower())
    hits = sum(w in HINGLISH for w in latin)
    mr_hits = sum(w in _mr_roman_words() for w in latin) if "Marathi" in config.allowed_languages() else 0
    if dev_words >= 3:
        if (current == "Marathi" or call_language == "Marathi") and "Marathi" in config.allowed_languages():
            return "Marathi"
        return allowed(call_language)
    if dev_words == 0:
        if mr_hits >= 2 and "Marathi" in config.allowed_languages():
            return "Marathi"
        if hits >= 2:
            return "Marathi" if (current == "Marathi" or call_language == "Marathi") and "Marathi" in config.allowed_languages() else "Hindi"
        if len(latin) >= 4 and hits == 0 and mr_hits == 0:
            return "English"
    return current


def reply_instruction(lang: str) -> str:
    extra = " Write it in Devanagari script; keep brand names and pack sizes in English letters." \
        if lang in ("Hindi", "Marathi") else ""
    return f"The retailer's last message was in {lang}. Reply in {lang}.{extra}"
