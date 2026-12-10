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


def test_sarvam_fixed_to_call_language_codemix():
    from app.providers.stt import _sarvam_params, _script_language
    assert _sarvam_params("Hindi") == {"model": "saarika:v2.5", "language_code": "hi-IN", "mode": "codemix"}
    assert _sarvam_params("Marathi") == {"model": "saarika:v2.5", "language_code": "mr-IN"}
    assert _sarvam_params("English")["language_code"] == "en-IN"
    assert _script_language("हाँ कर दो") == "Hindi" and _script_language("Can you talk in English?") == "English"
    assert _script_language("हो पाठवा", "Marathi") == "Marathi"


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


def test_other_indic_scripts_become_devanagari():
    from app.providers.stt import to_devanagari
    assert to_devanagari("Yes બોલો") == "Yes बोलो"                  # Gujarati (voice test 2)
    assert to_devanagari("ಹಾಂ ಕರ್ದೋ") == "हां कर्दो"                 # Kannada (voice test 1)


def test_long_sentence_is_split_for_tts():
    from app.server import split_sentences
    long = ("Your order is Saffola Oats 500 g 13 pieces at 152 rupees each line total 1976 rupees, Saffola Oats "
            "1 kg 9 pieces at 280 rupees each line total 2520 rupees, Saffola Gold 1 litre 13 pieces total 2184")
    assert len(split_sentences(long)) >= 2
