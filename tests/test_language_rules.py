"""Multilingual rules (10 Dec rework): STT auto-detects, code decides the reply language every turn.
Each case below is from the design doc; several are real voice-test failures."""
import json

import pytest

from app import config, language
from app.agent import Agent, _language_candidate, answer_only, real_english_words, resolve_language
from app.oms import OMS
from app.providers import tts
from app.providers.stt import Transcript
from tests.test_agent import scripted


@pytest.fixture
def oms(tmp_path):
    return OMS(tmp_path / "oms.sqlite3")


# ---------------------------------------------------------------- rule order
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


def test_rule2_unclear_turn_never_switches():
    assert resolve_language("Change it to 8 pieces, please", "Hindi", "Hindi", "en-IN", confidence=0.30) == "Hindi"
    assert resolve_language("మీకు ఎన్ని కావాలి చెప్పండి", "Hindi", "Hindi", "te-IN", confidence=0.44) == "Hindi"


@pytest.mark.parametrize("text,expected", [
    ("I'm busy", "Hindi"),                                        # real failure: STT turned "अभी बिज़ी" into this
    ("Yes, National Stores", "Hindi"),                           # real failure: "हाँ नेशनल स्टोर्स"
    ("10", "Hindi"),                                              # real failure: "das" came back as "10", tagged English
    ("2 Box Safola Gold", "Hindi"),                              # brand (misheard), unit, number
    ("that's all", "Hindi"),
    ("yes", "Hindi"),
    ("Change it to 8 pieces, please", "Hindi"),                  # 3+ English words, but one turn only
    ("das piece bhej do", "Hindi"),                              # romanised Hindi
])
def test_rule5_latin_needs_three_real_english_words(text, expected):
    assert resolve_language(text, "Hindi", "Hindi", "en-IN", 0.95, shop_name="National Stores") == expected


def test_store_brand_unit_and_number_words_are_not_english():
    assert real_english_words("Yes, National Stores", "National Stores") == ["yes"]
    assert real_english_words("2 Box Safola Gold 1 litre, twelve packs") == []
    assert real_english_words("Change it to 8 pieces, please") == ["change", "it", "to", "please"]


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



# ---------------------------------------------------------------- 10 Dec (2): stricter switching (Marathi voice call bug)
def _two_turns(text, current, preferred, tag, conf):
    st = {}
    first = resolve_language(text, current, preferred, tag, conf, state=st)
    second = resolve_language(text, first, preferred, tag, conf, state=st)
    return first, second


def test_marathi_call_gujarati_tag_low_confidence_stays_marathi_and_is_go_ahead(oms):
    """The bug: "हो बोलो" came back as "હો બોલો" tagged Gujarati at 0.65; the whole call switched to Gujarati."""
    from app import tools
    assert resolve_language("હો બોલો", "Marathi", "Marathi", "gu-IN", 0.65, state={}) == "Marathi"
    assert tools._GO_AHEAD.search("હો બોલો") and tools._ID_YES.search("હો બોલો")      # = Marathi "हो बोला"
    a = Agent("R069", oms, chat=scripted("धन्यवाद जी!"))                                   # City Kirana Store
    a.opening()
    a.respond("હો બોલો", stt_language="gu-IN", confidence=0.65)
    assert a.session.language == "Marathi" and a.session.identity_verified                # shop confirmed


def test_hindi_haan_in_marathi_call_stays_marathi():
    assert resolve_language("हाँ", "Marathi", "Marathi", "hi-IN", 0.9, state={}) == "Marathi"


def test_gujarati_ma_bolo_switches_immediately():
    assert resolve_language("Gujarati ma bolo", "Marathi", "Marathi", "en-IN", 0.9, state={}) == "Gujarati"


def test_two_long_confident_hindi_turns_in_marathi_call_switch():
    text = "मुझे इस बार पैराशूट के बारह पैक और सफोला के दो पैक भेज दीजिए"
    assert _two_turns(text, "Marathi", "Marathi", "hi-IN", 0.95) == ("Marathi", "Hindi")


def test_one_confident_turn_is_not_enough_and_a_break_resets():
    st = {}
    long_hi = "मुझे इस बार पैराशूट के बारह पैक भेज दीजिए"
    assert resolve_language(long_hi, "Marathi", "Marathi", "hi-IN", 0.95, state=st) == "Marathi"
    assert resolve_language("हो", "Marathi", "Marathi", "mr-IN", 0.95, state=st) == "Marathi"     # breaks the run
    assert resolve_language(long_hi, "Marathi", "Marathi", "hi-IN", 0.95, state=st) == "Marathi"  # starts again


@pytest.mark.parametrize("text,conf", [
    ("मुझे इस बार पैराशूट के बारह पैक भेज दीजिए", 0.79),          # long but below 0.8
    ("Please send twelve packs of Parachute today", 0.5),
])
def test_never_switch_below_point_eight(text, conf):
    assert _two_turns(text, "Marathi", "Marathi", None, conf) == ("Marathi", "Marathi")


@pytest.mark.parametrize("text", ["हो", "ok", "హా సరే", "yes 12", "हो बोलो जी", "ಹೌದು ಸರಿ ಹನ್ನೆರಡು"])
def test_short_or_answer_only_replies_never_switch(text):
    assert _two_turns(text, "Marathi", "Marathi", "hi-IN", 1.0) == ("Marathi", "Marathi")


def test_answer_only_detects_yes_no_number_words_in_any_script():
    assert answer_only("हो बोलो") and answer_only("હો બોલો") and answer_only("ok 12") and answer_only("ಹೌದು ಸರಿ")
    assert not answer_only("मुझे बारह पैक भेज दीजिए")


@pytest.mark.parametrize("text,tag", [
    ("అవునండి, పన్నెండు ప్యాక్లు పంపండి ఈరోజే సాయంత్రం లోపల", "te-IN"),
    ("હા, બાર પેક મોકલો આજે સાંજ સુધીમાં જરૂર", "gu-IN"),
])
def test_language_outside_preferred_hindi_english_needs_explicit_phrase(text, tag):
    assert _two_turns(text, "Marathi", "Marathi", tag, 1.0) == ("Marathi", "Marathi")


def test_preferred_language_comes_back_after_two_turns():
    """A Telugu retailer whose call went to Hindi: two long confident Telugu turns bring it back."""
    text = "అవునండి, పన్నెండు ప్యాక్లు పంపండి ఈరోజే సాయంత్రం లోపల"
    assert _two_turns(text, "Hindi", "Telugu", "te-IN", 1.0) == ("Hindi", "Telugu")


@pytest.mark.parametrize("text,current,preferred,tag,expected", [
    ("मला दहा पॅक पाठवा आणि दोन बॉक्स पण", "Hindi", "Marathi", "mr-IN", "Marathi"),
    ("हाँ जी बारह पैक भेज दो", "Marathi", "Marathi", "hi-IN", "Hindi"),
    ("ಹೌದು, ಹನ್ನೆರಡು ಪ್ಯಾಕ್ ಕಳಿಸಿ", "Hindi", "Kannada", "kn-IN", "Kannada"),
    ("હા, બાર પેક મોકલો", "Hindi", "Gujarati", "gu-IN", "Gujarati"),
    ("হ্যাঁ, বারো প্যাক পাঠান", "Hindi", "Bengali", "bn-IN", "Bengali"),
    ("হয়, বাৰটা পেকেট পঠিয়াই দিয়ক", "Hindi", "Assamese", "bn-IN", "Assamese"),   # ৰ: Assamese even if tagged Bengali
    ("Change it to 8 pieces, please", "Hindi", "Hindi", "en-IN", "English"),
    ("das piece bhej do", "English", "Hindi", "en-IN", "Hindi"),
])
def test_language_candidate_per_script(text, current, preferred, tag, expected):
    """Which language a turn is in (the switch itself still needs the guards above)."""
    assert _language_candidate(text, current, preferred, tag, "") == expected


def test_two_long_english_turns_switch(oms):
    a = Agent("R022", oms, chat=scripted("ठीक है जी।", "Sure, I'll note that."))
    a.respond("Please change it to eight pieces instead", stt_language="en-IN", confidence=0.95)
    assert a.session.language == "Hindi"
    a.respond("And send the order by tomorrow evening", stt_language="en-IN", confidence=0.95)
    assert a.session.language == "English"
