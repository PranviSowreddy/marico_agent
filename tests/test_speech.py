"""Speech adapters without network: confidence flag, language names, provider fallback."""
from app.providers import stt, tts
from app.providers.speech_lang import name_for
from app.providers.stt import Transcript


def test_low_confidence_is_flagged_for_agent():
    assert Transcript("para... da", "Hindi", 0.2, "x", 0).for_agent().startswith("[low-confidence transcript]")
    assert Transcript("Parachute 10", "Hindi", 0.9, "x", 0).for_agent() == "Parachute 10"
    assert Transcript("Parachute 10", "Hindi", None, "x", 0).for_agent() == "Parachute 10"
    assert Transcript("  ", "Hindi", 0.9, "x", 0).low_confidence


def test_language_names():
    assert name_for("hi-IN") == "Hindi" and name_for("en-IN") == "English" and name_for("english") == "English"


def test_stt_falls_back(monkeypatch):
    def boom(*a):
        raise RuntimeError("503")
    monkeypatch.setattr(stt, "_PROVIDERS", {"sarvam": boom, "groq_whisper": lambda *a: ("haan ji", "Hindi", 0.8)})
    t = stt.transcribe(b"x")
    assert t.provider == "groq_whisper" and t.text == "haan ji" and "503" in t.errors[0]


def test_tts_falls_back(monkeypatch):
    def boom(*a):
        raise RuntimeError("quota")
    monkeypatch.setattr(tts, "_PROVIDERS", {"sarvam": boom, "edge": lambda text, lang: (b"mp3", "audio/mpeg")})
    s = tts.speak("नमस्ते", "Hindi")
    assert s.provider == "edge" and s.mime == "audio/mpeg"
