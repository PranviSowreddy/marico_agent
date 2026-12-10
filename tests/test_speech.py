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


def test_tts_cache_repeats_are_free(monkeypatch):
    calls = []
    monkeypatch.setattr(tts, "_PROVIDERS", {"sarvam": lambda t, l: (calls.append(t) or b"wav", "audio/wav"), "edge": None})
    tts._CACHE.clear()
    a, b = tts.speak("नमस्ते जी", "Hindi"), tts.speak("नमस्ते जी", "Hindi")
    assert len(calls) == 1 and b.audio == a.audio and b.characters == 0


def test_sentence_split():
    from app.server import split_sentences
    assert split_sentences("नमस्ते जी, मैं Asha हूँ। मैं आपका ऑर्डर लेने के लिए कॉल कर रही हूँ।") == \
        ["नमस्ते जी, मैं Asha हूँ। मैं आपका ऑर्डर लेने के लिए कॉल कर रही हूँ।"]   # short first part merged
    assert len(split_sentences("Your order is Parachute 500 ml, 10 pieces, total 1,760 rupees. Shall I confirm this order now?")) == 2
    assert split_sentences("Parachute Coconut Oil 500 ml के 12 पैक जोड़ दिए। और कुछ?") == \
        ["Parachute Coconut Oil 500 ml के 12 पैक जोड़ दिए।", "और कुछ?"]       # keep short follow-up cacheable


def test_tts_disk_cache_survives_memory_clear(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "TTS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "TTS_DISK_CACHE", True)
    calls = []
    def fake_sarvam(text, lang):
        calls.append(text)
        return b"wav-bytes", "audio/wav"
    monkeypatch.setattr(tts, "_sarvam", fake_sarvam)
    monkeypatch.setitem(tts._PROVIDERS, "sarvam", fake_sarvam)
    tts._CACHE.clear()
    a = tts.speak("और कुछ?", "Hindi")
    tts._CACHE.clear()
    b = tts.speak("और कुछ?", "Hindi")
    assert len(calls) == 1 and b.audio == a.audio and b.characters == 0 and "cached" in b.provider


def test_sarvam_fixed_to_the_call_language():
    from app.providers.stt import _sarvam_params
    for lang, code in (("Hindi", "hi-IN"), ("Marathi", "mr-IN"), ("Telugu", "te-IN"), ("English", "en-IN"),
                       ("Tamil", "ta-IN"), ("Odia", "od-IN")):
        assert _sarvam_params(lang) == {"model": "saaras:v4", "language_code": code}   # no keyterm list


def test_marathi_tts_uses_mr_in(monkeypatch):
    seen = {}
    def fake_sarvam(text, lang):
        from app.providers.speech_lang import CODES
        seen["code"] = CODES.get(lang)
        return b"wav", "audio/wav"
    monkeypatch.setattr(tts, "_PROVIDERS", {"sarvam": fake_sarvam, "edge": None})
    tts._CACHE.clear()
    sp = tts.speak("नमस्कार जी!", "Marathi")
    assert seen["code"] == "mr-IN" and sp.provider == "sarvam"


def test_telugu_tts_and_stt_preserve_telugu(monkeypatch):
    seen = {}
    def fake_sarvam_tts(text, lang):
        from app.providers.speech_lang import CODES
        seen["tts_code"] = CODES.get(lang)
        return b"wav", "audio/wav"
    monkeypatch.setattr(tts, "_PROVIDERS", {"sarvam": fake_sarvam_tts, "edge": None})
    tts._CACHE.clear()
    sp = tts.speak("నమస్కారం అండి!", "Telugu")
    assert seen["tts_code"] == "te-IN" and sp.provider == "sarvam"
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"transcript": "పారాచూట్ 10 ప్యాక్‌లు పంపండి", "language_code": "te-IN",
                                "language_probability": 0.95}
    monkeypatch.setattr(stt.httpx, "post", lambda *a, **kw: seen.update(stt_data=kw["data"]) or Resp())
    tr = stt.transcribe(b"x", call_language="Telugu")
    assert seen["stt_data"]["language_code"] == "te-IN"
    assert tr.text == "పారాచూట్ 10 ప్యాక్‌లు పంపండి" and tr.language == "Telugu" and tr.confidence == 0.95


def test_stt_keeps_each_script_and_tag(monkeypatch):
    """Text comes back in the spoken language's own script (no remapping to Devanagari)."""
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"transcript": "ஆமாங்க, 12 பேக் அனுப்புங்க.", "language_code": "ta-IN",
                                "language_probability": 1.0}
    monkeypatch.setattr(stt.httpx, "post", lambda *a, **kw: Resp())
    tr = stt.transcribe(b"x")
    assert tr.text == "ஆமாங்க, 12 பேக் அனுப்புங்க." and tr.language == "Tamil"


def test_long_sentence_is_split_for_tts():
    from app.server import split_sentences
    long = ("Your order is Saffola Oats 500 g 13 pieces at 152 rupees each line total 1976 rupees, Saffola Oats "
            "1 kg 9 pieces at 280 rupees each line total 2520 rupees, Saffola Gold 1 litre 13 pieces total 2184")
    assert len(split_sentences(long)) >= 2
