"""Multilingual rules (10 Dec rework): STT auto-detects, code decides the reply language every turn.
Each case below is from the design doc; several are real voice-test failures."""
import json

import pytest

from app import config, language
from app.agent import Agent, resolve_language
from app.oms import OMS
from app.providers import tts
from app.providers.stt import Transcript
from tests.test_agent import scripted


@pytest.fixture
def oms(tmp_path):
    return OMS(tmp_path / "oms.sqlite3")


# ---------------------------------------------------------------- explicit requests are the only switch
@pytest.mark.parametrize("text,current,expected", [
    ("Can you talk in English?", "Hindi", "English"),
    ("इंग्लिश में बोलो", "Hindi", "English"),
    ("कॅन यू टॉक इन इंग्लिश", "Hindi", "English"),
    ("Hindi mein baat karo", "English", "Hindi"),
    ("मराठीत बोला", "Hindi", "Marathi"),
    ("telugulo matladandi", "Hindi", "Telugu"),
])
def test_rule1_explicit_request_always_switches(text, current, expected):
    assert resolve_language(text, current, current, stt_language="hi-IN", confidence=0.9) == expected


def test_switch_is_logged(oms):
    a = Agent("R003", oms, chat=scripted("Sure, let's continue in English."))
    a.respond("Can you talk in English?", stt_language="en-IN", confidence=0.99)
    assert any(e["kind"] == "language_switch" and e["to"] == "English" for e in a.session.events)


# ---------------------------------------------------------------- voice from the reply's script
@pytest.mark.parametrize("text,call,voice", [
    ("మీ ఆర్డర్: Parachute 500 ml, 10 ప్యాక్‌లు.", "Hindi", "Telugu"),
    ("உங்க ஆர்டர்: Saffola Gold 1 litre, 12 பேக்.", "Tamil", "Tamil"),
    ("ठीक आहे, 12 पॅक पाठवते.", "Marathi", "Marathi"),
    ("Saffola Gold 1 litre के 12 पैक भेज दूँ?", "Hindi", "Hindi"),
    ("Saffola Gold 1 litre, 12 packs?", "Hindi", "English"),
    ("ਤੁਹਾਡਾ ਆਰਡਰ ਕਨਫਰਮ ਹੋ ਗਿਆ ਹੈ।", "Hindi", "Punjabi"),
])
def test_voice_is_picked_from_script(text, call, voice):
    assert language.language_for(text, call) == voice


def test_wrong_script_reply_is_detected_for_every_language():
    assert language.mismatch("ठीक है, 12 पैक भेज दूँ?", "Tamil")              # Devanagari in a Tamil reply
    assert not language.mismatch("உங்க ஆர்டர்: Saffola Gold 1 litre, 12 பேக்.", "Tamil")
    assert language.mismatch("Ungal order Saffola Gold 12 pack anuppattuma?", "Tamil")   # romanised
    assert language.mismatch("మీ ఆర్డర్ కన్ఫర్మ్ అయింది.", "English")


def test_turn_tag_format():
    assert language.reply_instruction("Telugu").startswith("[retailer is speaking Telugu: reply in Telugu]")
    assert "never romanised" in language.reply_instruction("Telugu")
    assert language.reply_instruction("English") == "[retailer is speaking English: reply in English]"


# ---------------------------------------------------------------- languages switch on with their line file
def test_language_is_enabled_by_its_line_file(tmp_path, monkeypatch):
    te = json.loads(config.line_file("Telugu").read_text(encoding="utf-8"))
    files = {"Telugu": config.line_file("Telugu"), "Marathi": config.line_file("Marathi")}
    monkeypatch.setattr(config, "line_file", lambda lang: files.get(lang, tmp_path / f"{lang.lower()}_lines.json"))
    language.bundle.cache_clear()
    try:
        assert "Tamil" not in config.allowed_languages()
        assert language.requested_unsupported("Tamil mein baat karo") == "Tamil"
        assert language.requested_unsupported("ஆமாங்க, 12 பேக் அனுப்புங்க") == "Tamil"
        (tmp_path / "tamil_lines.json").write_text(json.dumps({**te, "switch_to_telugu_phrases": [],
                                                               "switch_to_tamil_phrases": ["தமிழ்ல பேசுங்க"]}),
                                                   encoding="utf-8")
        language.bundle.cache_clear()
        assert "Tamil" in config.allowed_languages()
        assert language.requested_unsupported("Tamil mein baat karo") is None
        assert language.requested_language("தமிழ்ல பேசுங்க") == "Tamil"
        assert language.requested_language("Tamil mein baat karo") == "Tamil"
    finally:
        language.bundle.cache_clear()


# ---------------------------------------------------------------- STT + server
def test_unclear_audio_asks_to_repeat_in_current_language(oms, monkeypatch):
    from app import server
    a = Agent("R003", oms, chat=scripted())                       # any LLM call would fail the test
    call = server.Call.__new__(server.Call)
    call.agent, call.cost, sent = a, server.CallCost(), []
    call.push = sent.append
    monkeypatch.setattr(server.stt, "transcribe",
                        lambda *a_, **k: Transcript("can you talk in english", "English", 0.2, "sarvam", 0.1))
    call.heard_audio(b"x", "audio/wav", 1.0, voice=False)
    said = [m["text"] for m in sent if m["type"] == "agent"]
    assert said == ["माफ़ कीजिए जी, मैं समझ नहीं पाई। क्या आप दोबारा बोलेंगे?"]
    assert a.session.language == "Hindi"


def test_stt_tag_and_confidence_reach_the_agent(oms, monkeypatch):
    from app import server
    a = Agent("R003", oms, chat=scripted("సరే అండి, చెప్పండి."))
    call = server.Call.__new__(server.Call)
    call.agent, call.cost, sent = a, server.CallCost(), []
    call.push = sent.append
    monkeypatch.setattr(server.stt, "transcribe",
                        lambda *a_, **k: Transcript("తెలుగులో మాట్లాడండి", "Telugu", 0.99, "sarvam", 0.1))
    call.heard_audio(b"x", "audio/wav", 1.0, voice=False)
    assert a.session.language == "Telugu"


# ---------------------------------------------------------------- 10 Dec: the user's line files in data/
def test_languages_with_files_are_enabled():
    on = config.allowed_languages()
    for lang in ("Hindi", "English", "Marathi", "Telugu", "Kannada", "Malayalam", "Gujarati", "Bengali", "Assamese"):
        assert lang in on
    for lang in ("Tamil", "Odia", "Punjabi"):
        assert lang in on
    assert "Urdu" not in on and language.requested_unsupported("Urdu mein baat karo") == "Urdu"


@pytest.mark.parametrize("reply,is_no", [
    ("இல்ல", True), ("illa", True), ("இல்ல, வேண்டாம்", True), ("illa sir vendaam", True),
    ("500 ml இல்ல 1 litre", False),                                   # "or" in spoken Tamil
    ("Saffola Gold 500 ml illa 1 litre kudunga", False),
])
def test_tamil_illa_is_no_only_at_the_start_of_a_short_reply(reply, is_no):
    from app import tools
    assert bool(tools._NO.search(reply)) is is_no


def test_naa_is_never_a_number_word():
    from app import agent
    assert agent._bare_number("naa") is None and "naa" not in agent._AMBIGUOUS_NINE_WORDS


def test_switch_phrases_from_files():
    assert language.requested_language("ಕನ್ನಡದಲ್ಲಿ ಮಾತಾಡಿ") == "Kannada"
    assert language.requested_language("অসমীয়াত কওক") == "Assamese"
    assert language.requested_language("gujaratima bolo") == "Gujarati"
    assert language.requested_language("Bangla te bolun") == "Bengali"


def test_short_romanised_file_words_do_not_leak_into_other_languages():
    from app import agent, tools
    assert not tools._YES.search("maal nahi aa raha")          # "aa" is yes only in Malayalam
    assert agent._bare_number("no") is None                     # "no" is nine only in Assamese
    assert tools._NO.search("illa") and tools._YES.search("houdu")


@pytest.mark.parametrize("heard,sku", [
    ("ಪಾರಾಶೂಟ್ ಕೋಕೊನಟ್ ಆಯಿಲ್ 500 ಮಿಲಿಲೀಟರ್, 12 ಪ್ಯಾಕ್", "P001"),
    ("സഫോല ഗോൾഡ് 1 ലിറ്റർ 8 പാക്ക്", "P006"),
    ("પેરાશૂટ કોકોનટ ઓઇલ 500 મિલીલીટર બારપેક", "P001"),
    ("সফলা গোল্ড 1 লিটার 8 প্যাক", "P006"),
    ("பாரஷூட் கோகோனட் ஆயில் 500 மில்லிலிட்டர் 12 பேக்", "P001"),
    ("லிவோன்ஸியம் 50 மில்லி லிட்டர் 12 பேக்", "P013"),
    ("ସଫୋଲା ଗୋଲ୍ଡ 1 ଲିଟର ବାର ପ୍ୟାକ୍", "P006"),
    ("ਨਿਹਾਲ ਨੈਚੁਰਲਸ ਕੋਕੋਨਟ ਆਇਲ 200 ਮਿਲੀਲੀਟਰ", "P017"),
])
def test_native_script_brand_names_find_the_sku(heard, sku):
    from app import catalog
    from app.data import get_store
    r = catalog.search(heard, "R003", get_store())
    assert r.status == "exact" and r.candidates[0].sku_id == sku


def test_assamese_is_spoken_with_the_bengali_voice(monkeypatch):
    sent = {}
    class R:
        def raise_for_status(self): pass
        def json(self): return {"audios": [""]}
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    monkeypatch.setattr(tts.httpx, "post", lambda url, **kw: sent.update(kw["json"]) or R())
    tts._sarvam("অৰ্ডাৰটো কনফাৰ্ম কৰিম নেকি?", "Assamese")
    assert sent["target_language_code"] == "bn-IN" and "ৰ" not in sent["text"]
    assert language.language_for("আপোনাৰ অৰ্ডাৰ", "Hindi") == "Assamese"


def test_file_greeting_and_read_back_for_a_new_language(oms):
    from app import tools
    kn = language.lines("Kannada")
    a = Agent("R003", oms, chat=scripted())
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 10})
    rb = tools.spoken_read_back(a.session, "Kannada")
    assert rb.startswith(kn["readback_intro"]) and "1,760" in rb


# ---------------------------------------------------------------- 10 Dec (3): preferred language; switch only on request
@pytest.mark.parametrize("text,tag,conf", [
    ("હો બોલો", "gu-IN", 0.65),                                               # the City Kirana Store bug
    ("હા, બાર પેક મોકલો આજે સાંજ સુધીમાં જરૂર, અને બે બોક્સ સફોલા પણ", "gu-IN", 1.0),   # long, confident Gujarati
    ("అవునండి, పన్నెండు ప్యాక్లు పంపండి ఈరోజే సాయంత్రం లోపల", "te-IN", 0.99),         # long, confident Telugu
    ("हाँ", "hi-IN", 0.9),
    ("मुझे इस बार पैराशूट के बारह पैक और सफोला के दो पैक भेज दीजिए", "hi-IN", 1.0),  # long, confident Hindi
    ("Please send twelve packs of Parachute coconut oil by tomorrow evening", "en-IN", 1.0),
])
def test_marathi_call_stays_marathi_whatever_the_tag_length_or_confidence(oms, text, tag, conf):
    a = Agent("R069", oms, chat=scripted("ठीक आहे जी.", "ठीक आहे जी.", "ठीक आहे जी."))   # City Kirana Store, Marathi
    for _ in range(3):                                                       # never, however many turns in a row
        a.respond(text, stt_language=tag, confidence=conf)
        assert a.session.language == "Marathi"
    assert any(e["kind"] == "stt_tag_ignored" for e in a.session.events) or tag == "mr-IN"


def test_gujarati_script_go_ahead_still_counts_in_marathi_call(oms):
    from app import tools
    assert tools._GO_AHEAD.search("હો બોલો") and tools._ID_YES.search("હો બોલો")      # = Marathi "हो बोला"
    a = Agent("R069", oms, chat=scripted("धन्यवाद जी!"))
    a.opening()
    a.respond("હો બોલો", stt_language="gu-IN", confidence=0.65)
    assert a.session.language == "Marathi" and a.session.identity_verified


def test_speak_in_english_switches_and_marathit_bola_switches_back(oms):
    a = Agent("R069", oms, chat=scripted("Sure, we can talk in English.", "ठीक आहे, मराठीत बोलूया."))
    a.respond("speak in English", stt_language="en-IN", confidence=0.99)
    assert a.session.language == "English"
    a.respond("मराठीत बोला", stt_language="mr-IN", confidence=0.99)
    assert a.session.language == "Marathi"


@pytest.mark.parametrize("heard,call", [                      # live STT output with the call's language code
    ("కెన్ యు స్పీక్ ఇన్ ఇంగ్లీష్?", "Telugu"), ("कॅन यू स्पीक इन इंग्लिश?", "Marathi"),
    ("इंग्लिश मध्ये बोलो.", "Marathi"), ("ஸ்பீக் இன் இங்கிலீஷ் ப்ளீஸ்.", "Tamil"),
    ("ಟಾಕ್ ಇನ್ ಇಂಗ್ಲಿಷ್.", "Kannada"), ("ক্যান ইউ স্পিক ইন ইংলিশ?", "Bengali"),
    ("କ୍ୟାନ୍ ୟୁ ସ୍ପିକ୍ ଇନ୍ ଇଂଲିଶ୍?", "Odia"), ("ਕੈਨ ਯੂ ਸਪੀਕ ਇਨ ਇੰਗਲਿਸ਼?", "Punjabi"),
    ("കാൻ യു സ്പീക്ക് ഇൻ ഇംഗ്ലീഷ്?", "Malayalam"),
])
def test_english_request_transliterated_by_call_language_stt(heard, call):
    assert resolve_language(heard, call, call) == "English"


def test_switch_back_requests_heard_by_english_stt():
    assert resolve_language("Marathit bola.", "English", "Marathi") == "Marathi"
    assert resolve_language("હિન્દીમાં વાત કરો.", "Gujarati", "Gujarati") == "Hindi"


def test_mentioning_a_language_is_not_a_request():
    assert resolve_language("మీ ఇంగ్లీష్ ప్రోడక్ట్స్ బాగున్నాయి కానీ నాకు వద్దు", "Telugu", "Telugu") == "Telugu"
    assert resolve_language("mujhe English nahi aati", "Hindi", "Hindi") == "Hindi"


def test_stt_uses_the_call_language_code(monkeypatch):
    from app.providers import stt
    sent = {}

    class R:
        def raise_for_status(self): pass
        def json(self): return {"transcript": "हो", "language_code": "mr-IN", "language_probability": 0.9}
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    monkeypatch.setattr(stt.httpx, "post", lambda url, **kw: sent.update(kw["data"]) or R())
    stt.transcribe(b"x", call_language="Marathi")
    assert sent == {"model": "saaras:v4", "language_code": "mr-IN"}
    stt.transcribe(b"x", call_language="English")                            # after an explicit switch
    assert sent["language_code"] == "en-IN"


def test_server_passes_current_language_to_stt(oms, monkeypatch):
    from app import server
    a = Agent("R069", oms, chat=scripted("Sure.", "ठीक आहे."))
    call = server.Call.__new__(server.Call)
    call.agent, call.cost, seen = a, server.CallCost(), []
    call.push = lambda m: None
    heard = iter(["speak in English", "Marathit bola"])

    def fake(audio, fn, mime, secs, call_language):
        seen.append(call_language)
        return Transcript(next(heard), None, 0.99, "sarvam", 0.1)
    monkeypatch.setattr(server.stt, "transcribe", fake)
    call.heard_audio(b"x", "audio/wav", 1.0, voice=False)
    call.heard_audio(b"x", "audio/wav", 1.0, voice=False)
    assert seen == ["Marathi", "English"]                                    # mr-IN, then en-IN after the switch
