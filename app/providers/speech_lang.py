"""Language name <-> BCP-47 code used by Sarvam / browsers."""
CODES = {"Hindi": "hi-IN", "English": "en-IN", "Tamil": "ta-IN", "Telugu": "te-IN", "Kannada": "kn-IN",
         "Malayalam": "ml-IN", "Bengali": "bn-IN", "Gujarati": "gu-IN", "Marathi": "mr-IN", "Odia": "od-IN",
         "Assamese": "as-IN", "Punjabi": "pa-IN"}
NAMES = {v: k for k, v in CODES.items()}


def name_for(code_or_name: str | None) -> str | None:
    if not code_or_name:
        return None
    if code_or_name in CODES:
        return code_or_name
    c = code_or_name.strip()
    return NAMES.get(c) or {"hi": "Hindi", "en": "English", "hindi": "Hindi", "english": "English"}.get(c.lower()) \
        or c.capitalize()
