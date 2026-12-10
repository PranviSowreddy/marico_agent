"""Agent loop + provider fallback, with a scripted fake LLM (no network)."""
import json

import pytest

from app import config
from app.agent import Agent
from app.oms import OMS
from app.providers import llm
from app.providers.llm import LLMReply


def call(name, **args):
    return {"id": f"c_{name}", "name": name, "arguments": json.dumps(args)}


def scripted(*steps):
    """Fake chat(): returns each step in turn; a step is a str (speech) or a list of tool calls."""
    it = iter(steps)
    seen = []

    def chat(messages, tools=None, **_):
        seen.append({"tools": bool(tools), "messages": list(messages)})
        step = next(it)
        if isinstance(step, str):
            return LLMReply(step, [], "fake", "fake")
        return LLMReply("", step, "fake", "fake", 10, 5)
    chat.seen = seen
    return chat


@pytest.fixture
def oms(tmp_path):
    return OMS(tmp_path / "oms.sqlite3")


def test_full_order_through_agent_loop(oms):
    """The real flow, turn by turn. Code verifies the shop on "haan ji", speaks the read-back and the
    confirmation itself (no LLM call for those), and closes the call with ORDER_PLACED."""
    chat = scripted(
        "धन्यवाद जी! आपका रेगुलर ऑर्डर लेने के लिए कॉल किया है — अभी दो मिनट बात हो सकती है?",   # turn 1
        [call("add_item", sku_id="P001", quantity=15)], "15 पैक जोड़ दिए। और कुछ?",              # turn 2
        [call("offer_cross_sell")], "Livon Serum 50 ml का ट्रायल पैक लेना चाहेंगे?",            # turn 3
        [call("record_cross_sell_response", accepted=False)], [call("read_back_order")],          # turn 4
        [call("confirm_order")],                                                                 # turn 5
    )
    a = Agent("R003", oms, chat=chat)
    a.opening()
    a.respond("haan ji")
    assert a.session.identity_verified                                   # verified in code
    a.respond("Parachute 500 ml 15 bhej do")
    a.respond("nahi, aur kuch nahi chahiye")         # answer to "और कुछ?": the LLM offers the cross-sell
    rb = a.respond("nahi, trial nahi chahiye")
    assert rb.startswith("आपका ऑर्डर: Parachute Coconut Oil 500 ml, 15 पैक।")
    done = a.respond("haan confirm")
    assert done.startswith("आपका ऑर्डर कन्फ़र्म हो गया है") and "2,640" in done
    assert a.ended and a.session.outcome == "ORDER_PLACED"
    [order] = oms.orders(a.session.call_id)
    assert order["lines"][0]["quantity_units"] == 15
    assert a.usage["llm_calls"] == 8          # no LLM calls for greeting, read-back or confirmation speech


def test_cross_sell_answer_needs_a_later_turn(oms):
    from app.tools import call_tool
    s = Agent("R003", oms, chat=scripted()).session
    call_tool(s, "verify_identity", {"confirmed": True})
    s.last_retailer_text = "Parachute 500 ml 10 bhej do"
    call_tool(s, "add_item", {"sku_id": "P001", "quantity": 10})
    s.last_retailer_text = "bas itna hi"
    call_tool(s, "offer_cross_sell", {})
    assert call_tool(s, "record_cross_sell_response", {"accepted": False})["error"] == "not_asked_yet"
    s.last_retailer_text = "nahi chahiye"
    assert call_tool(s, "record_cross_sell_response", {"accepted": False})["ok"]


@pytest.mark.parametrize("heard,verified", [
    ("हाँ बोलो जी", True), ("Pakka.", True), ("haan ji", True), ("ji", True), ("bilkul", True),   # call A, 9 Dec
    ("Hello", False), ("who is this?", False), ("kaun bol raha hai?", False),
])
def test_clear_affirmative_verifies_shop_in_code(oms, heard, verified):
    a = Agent("R003", oms, chat=scripted("ठीक है जी।", "ठीक है जी।"))
    a.opening()
    a.respond(heard)
    assert a.session.identity_verified is verified


def test_tool_error_is_fed_back_not_raised(oms):
    chat = scripted([call("add_item", sku_id="P001", quantity=5)], "पहले बताइए, आप कौन बोल रहे हैं?")
    a = Agent("R003", oms, chat=chat)
    a.respond("5 Parachute bhej do")
    tool_msg = [m for m in a.messages if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["error"] == "identity_not_verified"
    assert not oms.orders(a.session.call_id)


def test_malformed_arguments_become_error(oms):
    bad = {"id": "x", "name": "search_products", "arguments": "{not json"}
    a = Agent("R003", oms, chat=scripted([bad], "माफ़ कीजिए जी, फिर से बोलिए?"))
    assert a.respond("parachute") == "माफ़ कीजिए जी, फिर से बोलिए?"
    assert "bad_arguments" in [m for m in a.messages if m["role"] == "tool"][0]["content"]


def test_tool_rounds_are_capped(oms):
    steps = [[call("check_stock", sku_id="P001")]] * config.MAX_TOOL_ROUNDS + ["स्टॉक है जी।"]
    chat = scripted(*steps)
    a = Agent("R003", oms, chat=chat)
    assert a.respond("stock?") == "स्टॉक है जी।"
    assert chat.seen[-1]["tools"] is False  # last round forced to speak


def test_dnc_retailer_never_reaches_llm(oms):
    from app.tools import CallBlocked
    with pytest.raises(CallBlocked):
        Agent("R001", oms, chat=scripted())


def test_provider_fallback(monkeypatch):
    class Boom:
        class chat:
            class completions:
                @staticmethod
                def create(**_): raise RuntimeError("429 rate limited")

    class OK:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    from types import SimpleNamespace as N
                    return N(choices=[N(message=N(content="hi", tool_calls=None))],
                             usage=N(prompt_tokens=3, completion_tokens=1))

    fake = {"haiku": Boom, "openrouter": Boom, "groq": None, "gemini": OK}
    monkeypatch.setattr(llm, "_client", lambda p: fake[p["name"]])
    monkeypatch.delenv("LLM_ONLY", raising=False)
    r = llm.chat([{"role": "user", "content": "x"}])
    assert r.provider == "gemini" and r.content == "hi"
    assert len(r.errors) == 3 and "429" in r.errors[0]


def test_bracketed_directions_removed():
    from app.agent import clean_speech
    assert clean_speech("आपका दिन शुभ हो! [call ends]") == "आपका दिन शुभ हो!"


def test_clean_speech():
    from app.agent import clean_speech
    raw = "**Parachute** 500 ml​​, 15 pieces.\n- total 2,640 rupees *end_call(ORDER_PLACED)*"
    assert clean_speech(raw) == "Parachute 500 ml, 15 pieces. total 2,640 rupees"


def test_opening_is_template_with_ai_disclosure(oms):
    chat = scripted()
    a = Agent("R003", oms, chat=chat)
    text = a.opening()
    assert "AI" in text and "Friends Provisions" in text
    assert chat.seen == [] and not a.session.identity_checked
    assert a.messages[-1] == {"role": "assistant", "content": text}


def test_opening_without_template_uses_llm_without_tools(oms):
    chat = scripted("வணக்கம், நான் Asha, Marico-வின் AI sales assistant.")
    a = Agent("R003", oms, chat=chat)
    a.session.language = "Urdu"                    # no greeting template (every Indian language now has one)
    a.opening()
    assert chat.seen[0]["tools"] is False and not a.session.identity_checked


def test_identity_cannot_be_unlocked_after_no(oms):
    from app.tools import call_tool, start_call
    s = start_call("R003", oms)
    call_tool(s, "verify_identity", {"confirmed": False})
    assert call_tool(s, "verify_identity", {"confirmed": True})["error"] == "identity_declined"
    assert call_tool(s, "get_retailer_context", {})["ok"] is False


def test_leaked_tool_text_falls_back(monkeypatch):
    from types import SimpleNamespace as N

    def client(text):
        return N(chat=N(completions=N(create=lambda **_: N(
            choices=[N(message=N(content=text, tool_calls=None))], usage=None))))
    fake = {"haiku": None, "openrouter": client('ok. { "tool": "add_item", "arguments": {} }'),
            "groq": client("Theek hai ji."), "gemini": None}
    monkeypatch.setattr(llm, "_client", lambda p: fake[p["name"]])
    monkeypatch.delenv("LLM_ONLY", raising=False)
    r = llm.chat([{"role": "user", "content": "x"}])
    assert r.provider == "groq" and len([e for e in r.errors if "leak" in e]) == 2   # retried once


def test_all_providers_down_does_not_crash(oms):
    def down(*a, **k):
        raise llm.AllProvidersFailed("all 429")
    a = Agent("R003", oms, chat=down)
    assert "दोबारा" in a.respond("haan ji bolo")
    assert [m["role"] for m in a.messages[-2:]] == ["user", "assistant"]  # history stays consistent


def test_llm_only_list(monkeypatch):
    monkeypatch.setenv("LLM_ONLY", "groq,gemini")
    assert [p["name"] for p in llm.providers()] == ["groq", "gemini"]


def test_gemini_gets_placeholder_signature_others_do_not():
    from app.providers.llm import _for_provider
    msgs = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "x", "arguments": "{}"}},
        {"id": "b", "type": "function", "function": {"name": "y", "arguments": "{}"},
         "extra_content": {"google": {"thought_signature": "REAL"}}}]}]
    g = _for_provider(msgs, "gemini")[0]["tool_calls"]
    assert g[0]["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
    assert g[1]["extra_content"]["google"]["thought_signature"] == "REAL"
    assert all("extra_content" not in tc for tc in _for_provider(msgs, "groq")[0]["tool_calls"])


@pytest.mark.parametrize("text,bad", [
    ("We will greet and ask.नमस्ते, मैं Asha हूँ", True),
    ("Let me check stock: ठीक है जी", True),
    ("We will deliver through your distributor as usual.", False),   # plain English speech is fine
    ("नमस्ते, मैं Asha हूँ, Marico की AI sales assistant।", False),
])
def test_planning_note_detection(text, bad):
    assert llm.leaked(text) is bad


def test_stage_direction_removed():
    from app.agent import clean_speech
    assert clean_speech("क्या मैं confirm करूँ?(Waiting for your जवाब)") == "क्या मैं confirm करूँ?"


def test_tool_name_in_speech_is_a_leak():
    assert llm.leaked("आपका दिन शुभ हो! (end_call)")
    assert not llm.leaked("Thank you, have a good day!")


@pytest.mark.parametrize("text,lang", [
    ("Parachute 500 ml 10 bhej do", "Hindi"),
    ("haan ji", "Hindi"),
    ("नहीं, 15 कर दो", "Hindi"),
    ("Actually let's continue in English, I don't need those.", "English"),
    ("I want 12 pieces of Parachute coconut oil 500 ml.", "English"),
    ("ok", "Hindi"),                                  # too short to tell: keep the current language
])
def test_language_detection(text, lang):
    from app.language import detect
    assert detect(text, "Hindi") == lang


def test_only_hindi_and_english_come_out(monkeypatch):
    from app import config
    from app.language import detect, allowed, requested_unsupported
    assert detect("दहा पीस पाठवा", "Marathi") == "Marathi"
    assert allowed("Urdu") == "English"                       # no line file
    monkeypatch.setattr(config, "ENABLED_LANGUAGES", ("hi", "en"))
    assert detect("दहा पीस पाठवा", "Marathi") == "Hindi"
    assert requested_unsupported("मराठीत बोला") == "Marathi"


def test_reply_language_hint_sent_but_not_stored(oms):
    chat = scripted("जी, कितने पैक?", "Sure, how many pieces?")
    a = Agent("R003", oms, chat=chat)
    a.respond("I want to order Parachute coconut oil 500 ml", stt_language="en-IN", confidence=0.95)
    assert a.session.language == "Hindi"                              # one confident English turn: not yet
    a.respond("I need it delivered by tomorrow please", stt_language="en-IN", confidence=0.95)
    assert a.session.language == "English"                            # two in a row: switch
    assert "[retailer is speaking English: reply in English]" in chat.seen[1]["messages"][-1]["content"]
    assert all("retailer is speaking" not in str(m.get("content")) for m in a.messages[1:])


def test_hangup_closes_call_honestly(oms):
    from app.tools import call_tool
    a = Agent("R003", oms, chat=scripted())
    call_tool(a.session, "verify_identity", {"confirmed": True})
    call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 5})
    assert a.hangup() == "NO_ORDER" and a.ended     # unconfirmed lines are not an order
    assert oms.orders(a.session.call_id) == []


def test_trailing_end_call_is_honoured_other_leaks_are_not(monkeypatch):
    from types import SimpleNamespace as N

    def client(text):
        return N(chat=N(completions=N(create=lambda **_: N(
            choices=[N(message=N(content=text, tool_calls=None))], usage=None))))
    monkeypatch.setattr(llm, "_client", lambda p: client("धन्यवाद जी, आपका दिन शुभ हो!\n\n(end_call"))
    r = llm.chat([{"role": "user", "content": "x"}], only="groq")
    assert r.wants_end and r.content == "धन्यवाद जी, आपका दिन शुभ हो!"
    monkeypatch.setattr(llm, "_client", lambda p: client('ok {"confirm_order": {}} end_call'))
    with pytest.raises(llm.AllProvidersFailed):
        llm.chat([{"role": "user", "content": "x"}], only="groq")


def test_written_end_call_closes_call_with_code_outcome(oms):
    def chat(messages, tools=None, **_):
        return LLMReply("धन्यवाद जी!", [], "fake", "fake", wants_end=True)
    a = Agent("R003", oms, chat=chat)
    assert a.respond("bas, kuch nahi chahiye") == "धन्यवाद जी!"
    assert a.ended and a.session.outcome == "NO_ORDER"


def test_goodbye_with_unconfirmed_items_is_refused(oms):
    from app.tools import call_tool
    replies = iter([LLMReply("धन्यवाद जी!", [], "f", "f", wants_end=True),
                    LLMReply("आपका ऑर्डर: Parachute 500 ml, 10 पीस। कन्फ़र्म करूँ?", [], "f", "f")])
    a = Agent("R003", oms, chat=lambda m, t=None, **_: next(replies))
    call_tool(a.session, "verify_identity", {"confirmed": True})
    call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 10})
    assert "कन्फ़र्म" in a.respond("aur kuch nahi")
    assert not a.ended


def test_language_mismatch():
    from app.language import mismatch
    assert mismatch("Parachute Coconut Oil 500 ml – 10 units, कुल 1,760 rupees. क्या मैं इस ऑर्डर की पुष्टि करूँ?", "English")
    assert not mismatch("Parachute Coconut Oil 500 ml, 10 units, total 1,760 rupees. Shall I confirm?", "English")
    assert not mismatch("आपके ऑर्डर में Parachute Coconut Oil 500 ml के 15 पीस हैं, कुल 2,640 rupees।", "Hindi")
    assert mismatch("Your order has Parachute Coconut Oil 500 ml, 15 pieces. Confirm?", "Hindi")


def test_wrong_language_reply_is_rewritten(oms):
    replies = iter([LLMReply("Parachute 500 ml – 10 units, कुल 1,760 rupees. क्या मैं पुष्टि करूँ?", [], "f", "f"),
                    LLMReply("Parachute 500 ml, 10 units, total 1,760 rupees. Shall I confirm?", [], "f", "f")])
    a = Agent("R003", oms, chat=lambda m, t=None, **_: next(replies))
    a.session.language = "English"
    out = a.respond("Yes, please read it back.")
    assert out.startswith("Parachute 500 ml, 10 units") and a.messages[-1]["content"] == out


def test_pack_choice_message_has_stock():
    from app.catalog import search
    r = search("10 litre Saffola Gold", "R003").as_dict()
    assert "10 x 1 litre (13 in stock)" in r["message"] and "2 x 5 litre (7 in stock)" in r["message"]


def test_complaint_words_trigger_hint(oms):
    chat = scripted("माफ़ कीजिए जी, मैं इसे दर्ज कर रही हूँ।")
    a = Agent("R003", oms, chat=chat)
    a.respond("haan main hi owner hoon, pichli delivery mein Saffola Oats 3 packet kam aaye the")
    assert "log_complaint" in chat.seen[0]["messages"][-1]["content"]


def test_complaint_is_logged_even_if_model_ignores_it(oms):
    a = Agent("R003", oms, chat=scripted("क्या आपके पास दो मिनट हैं?"))
    a.respond("haan main hi owner hoon, pichli Saffola Oats delivery 3 packs kam thi")
    assert [t["kind"] for t in oms.tasks(a.session.call_id)] == ["complaint"]


def test_hinglish_with_le_lijiye():
    from app.language import detect
    assert detect("Haan, 13 bottles Saffola Gold 1 litre le lijiye.", "Hindi", "Hindi") == "Hindi"


def test_didnt_hear_is_instant_and_in_current_language(oms):
    a = Agent("R003", oms, chat=scripted())          # any LLM call would raise StopIteration
    assert "दोबारा" in a.didnt_hear()
    a.session.language = "English"
    assert "say it again" in a.didnt_hear()


def test_ambiguous_first_answer_does_not_lock_owner_out(oms):
    # The model wrongly calls verify_identity(false) on "Saffola Gold 5 liter"; code refuses.
    chat = scripted([call("verify_identity", confirmed=False)],
                    "माफ़ कीजिए जी, Friends Provisions ही है ना?")
    a = Agent("R003", oms, chat=chat)
    a.opening()
    a.respond("Saffola Gold 5 liter")
    assert a.session.outcome is None and not a.session.identity_checked


def test_english_with_the_is_english():
    from app.language import detect
    assert detect("No, sir. Just the 20 bottles. No, sir. Just the 20 Parachute 500 ml.", "Hindi", "English") == "English"


@pytest.mark.parametrize("text,current,expected", [
    ("ok", "Hindi", "Hindi"), ("yes", "Hindi", "Hindi"),                      # short: never switch
    ("Can you talk in English?", "Hindi", "English"),                         # explicit request
    ("No, sir. Just the 20 Parachute 500 ml, nothing else.", "Hindi", "Hindi"),     # one turn never switches
    ("Saffola Gold 1 liter", "Hindi", "Hindi"),                               # product words only
    ("Hindi mein baat karo", "English", "Hindi"),
    ("हाँ ठीक है, भेज दो", "English", "English"),                        # one turn never switches
])
def test_reply_language_switches_only_on_clear_signal(text, current, expected):
    from app.language import reply_language
    assert reply_language(text, current, "Hindi") == expected


def test_human_request_always_escalates(oms):
    a = Agent("R003", oms, chat=scripted("ज़रूर जी, हमारे sales representative आपको call करेंगे।"))
    a.respond("mujhe kisi insaan se baat karni hai")
    assert [t["kind"] for t in oms.tasks(a.session.call_id)] == ["escalation"]


def test_misheard_brand_hint_reaches_llm(oms):
    chat = scripted("क्या आपका मतलब Saffola से है?")
    a = Agent("R003", oms, chat=chat)
    a.respond("mujhe safe oil chahiye")
    assert "Saffola" in chat.seen[0]["messages"][-1]["content"]


def test_greeting_is_warm_and_checks_shop(oms):
    text = Agent("R003", oms, chat=scripted()).opening()
    assert "AI" in text and "Friends Provisions" in text and "कैसे हैं" not in text


def test_no_after_suggestion_is_remembered(oms):
    from app.tools import call_tool
    a = Agent("R003", oms, chat=scripted("ठीक है जी। पिछली बार Saffola Gold 1 litre के 9 लिए थे, इस बार भी 9?"))
    call_tool(a.session, "verify_identity", {"confirmed": True})
    a._last_spoken = "पिछली बार आपने Saffola Oats 1 kg के 7 लिये थे, इस बार भी 7 भेज दूँ?"
    a.respond("Nahi, abhi nahi")
    assert a.session.declined == {"P010"}


# ---------------------------------------------------------------- voice test 2 regressions (9 Dec)
def test_bare_nine_after_yes_no_question_is_clarified_without_llm(oms):
    a = Agent("R003", oms, chat=scripted())                # any LLM call would raise StopIteration
    a._last_spoken = "Last time you took 7 Saffola Oats 1 kg, same again?"
    a.session.language = "English"
    assert a.respond("9.") == "Sorry, did you say no, or 9 packs?"
    a._last_spoken = "पिछली बार आपने Saffola Oats 1 kg के 7 लिए थे, इस बार भी 7 भेज दूँ?"
    a.session.language = "Hindi"
    assert "9 पैक" in a.respond("नौ")


def test_other_bare_number_must_be_confirmed_before_adding(oms):
    from app.tools import call_tool
    chat = scripted([call("add_item", sku_id="P010", quantity=12)], "12 packs of Saffola Oats 1 kg?")
    a = Agent("R003", oms, chat=chat)
    call_tool(a.session, "verify_identity", {"confirmed": True})
    a._last_spoken = "Last time you took 7 Saffola Oats 1 kg, same again?"
    a.session.language = "English"
    a.respond("12")
    assert a.session.order.lines == {} and "confirm" in chat.seen[0]["messages"][-1]["content"]


def test_never_an_empty_reply_when_tools_loop(oms):
    # The model keeps sending the same rejected call (voice test 2: 6 x add_item, then silence).
    looping = [[call("add_item", sku_id="P010", quantity=9)]] * (config.MAX_TOOL_ROUNDS + 1)
    a = Agent("R003", oms, chat=scripted(*looping))
    out = a.respond("haan")
    assert out.strip()
    assert out == "Saffola Oats 1 kg के कितने पैक चाहिए?"            # code-made clarification, not silence
    assert [e.get("reason") for e in a.session.events if e["kind"] == "empty_reply"] == ["repeated_refusal"]
    assert len([e for e in a.session.events if e["kind"] == "order_rejected"]) == 2   # stopped after 2


def test_never_an_empty_reply_when_speech_is_blank(oms):
    a = Agent("R003", oms, chat=scripted("   "))
    assert a.respond("haan ji").strip()
    assert any(e["kind"] == "empty_reply" for e in a.session.events)


def test_tool_calls_on_last_round_are_ignored(oms):
    n = iter(range(100))

    def chat(messages, tools=None, **_):          # a different (refused) call every round
        q = next(n) + 1
        return LLMReply("ठीक है जी।", [{"id": f"x{q}", "name": "add_item",
                                         "arguments": f'{{"sku_id":"P001","quantity":{q}}}'}], "f", "f")
    a = Agent("R003", oms, chat=chat)
    out = a.respond("haan")
    assert out and any(e["kind"] == "tool_calls_ignored" for e in a.session.events)


def test_read_back_is_spoken_by_code_short_sentences(oms):
    from app.tools import call_tool
    chat = scripted([call("read_back_order")],
                    "Your order: Saffola Oats 500 g, 13 pieces at 152 rupees each, line total 1,976 rupees, and ...")
    a = Agent("R003", oms, chat=chat)
    call_tool(a.session, "verify_identity", {"confirmed": True})
    a.session.last_retailer_text = None
    call_tool(a.session, "add_item", {"sku_id": "P009", "quantity": 13})
    call_tool(a.session, "offer_cross_sell", {})
    a.session.language = "English"
    out = a.respond("No, that's all, please read it back")
    assert out == "Your order: Saffola Oats 500 g, 13 packs. Total 1,976 rupees. Shall I confirm this order?"
    assert "152" not in out                                   # unit prices stay on screen only


def test_short_hindi_phrase_in_english_call_is_rewritten():
    from app.language import mismatch
    assert mismatch("और कुछ?", "English") and not mismatch("Anything else?", "English")



def test_insisting_on_more_than_stock_is_not_a_decline(oms):          # voice test 2 tool log
    a = Agent("R003", oms, chat=scripted("Only 43 are available. Shall I send 43?"))
    a._last_spoken = "Last time you took 7 Saffola Oats 1 kg. We have 43 in stock. Shall I send 43?"
    a.session.language = "English"
    a.respond("No, I want 50")
    assert "P010" not in a.session.declined
    a2 = Agent("R003", oms, chat=scripted("ठीक है जी।"))
    a2._last_spoken = "पिछली बार आपने Saffola Oats 1 kg के 7 लिए थे, इस बार भी 7 भेज दूँ?"
    a2.respond("Nahi, abhi nahi")
    assert "P010" in a2.session.declined                              # a real no still counts


def test_missed_call_callback_greeting_and_flow(oms):                   # feature 2
    a = Agent("R003", oms, chat=scripted(), reason="missed_call")
    text = a.opening()
    assert "मिस्ड कॉल" in text and "Friends Provisions" in text and "AI" in text
    assert "missed call" in a.messages[0]["content"]


def test_missed_call_still_respects_do_not_call(oms):
    from app.tools import CallBlocked
    with pytest.raises(CallBlocked):
        Agent("R001", oms, chat=scripted(), reason="missed_call")


@pytest.mark.parametrize("text,is_complaint", [
    ("Sorry, wrong number", False), ("galat number lag gaya", False), ("गलत नंबर है", False),   # live bug 9 Dec
    ("pichli baar wrong quantity aayi", True), ("maal galat aaya tha", True), ("delivery mein 3 packet kam aaye", True),
    ("गलत माल आया", True), ("last order had a damaged pack", True),
])
def test_complaint_detection_ignores_wrong_number(text, is_complaint):
    from app.agent import COMPLAINT
    assert bool(COMPLAINT.search(text)) is is_complaint


def test_margin_mentioned_once_then_note_stops(oms):                   # step 1b
    from app.tools import call_tool
    chat = scripted("पिछली बार Saffola Oats 500 g के 15 पैक लिए थे, अभी 13 हैं। इस पर आपका मार्जिन ₹38 प्रति पैक है। 13 भेज दूँ?",
                    "ठीक है जी। Saffola Oats 1 kg के 7 पैक भेज दूँ?")
    a = Agent("R003", oms, chat=chat)
    call_tool(a.session, "verify_identity", {"confirmed": True})
    a.respond("haan boliye")
    assert "margin_per_pack_inr" in chat.seen[0]["messages"][-1]["content"] and a.margin_said
    a.respond("nahi abhi nahi")
    assert "margin_per_pack_inr" not in chat.seen[1]["messages"][-1]["content"]


def test_card_margin_is_mrp_minus_billing():
    from app import recommend
    c = recommend.context_card("R003", True)
    assert {r["sku_id"]: r["margin_per_pack_inr"] for r in c["recommended"]} == {"P009": 38, "P010": 70, "P006": 42}


# --- Live test 10 Dec: discount, regional affirmatives, names, wrong number -------------------------------

def _verified(oms, *steps):
    a = Agent("R003", oms, chat=scripted("धन्यवाद जी! आपका रेगुलर ऑर्डर लेने के लिए कॉल किया है — अभी दो मिनट बात हो "
                                         "सकती है?", *steps))
    a.opening()
    a.respond("haan ji")
    assert a.session.identity_verified
    return a


def test_log_market_insight_never_fails_and_stores_once(oms):
    """Live bug: s.log(kind=...) clashed with log()'s own `kind`, so every call raised TypeError."""
    from app.tools import call_tool
    s = Agent("R003", oms, chat=scripted()).session
    r = call_tool(s, "log_market_insight", {"kind": "discount_request", "details": "asked 5%"})
    assert r["ok"]
    assert call_tool(s, "log_market_insight", {"kind": "discount_request", "details": "again"})["ok"]
    assert call_tool(s, "log_market_insight", {"kind": "weird", "note": "x"})["ok"]          # odd args tolerated
    kinds = [i["kind"] for i in oms.insights(s.call_id)]
    assert kinds == ["discount_request", "other"]                                          # one row per kind


@pytest.mark.parametrize("ask", ["Can I get 5% discount?", "I want 5% discount on product."])
def test_first_discount_ask_gets_refusal_and_is_logged(oms, ask):
    """Both live phrases: refused on the first ask (not "say that once more"), logged once, even though the
    model calls log_market_insight twice as Haiku did."""
    refusal = "I'm sorry, I can't offer a discount. Prices are fixed by the distributor. I've noted your request."
    ins = call("log_market_insight", kind="discount_request", details=ask)
    a = _verified(oms, [ins], [ins], refusal)
    a.session.language = "English"
    reply = a.respond(ask)
    assert reply == refusal
    assert not any(e["kind"] == "empty_reply" for e in a.session.events)
    assert [i["kind"] for i in oms.insights(a.session.call_id)] == ["discount_request"]
    assert "asked for a discount" in a.chat.seen[-1]["messages"][-1]["content"]            # turn note


def test_discount_logged_in_code_when_model_skips_tool(oms):
    a = _verified(oms, "Sorry, prices are fixed by the distributor, so I can't give a discount. I've noted it.")
    a.session.language = "English"
    a.respond("I want 5% discount on product.")
    assert [i["kind"] for i in oms.insights(a.session.call_id)] == ["discount_request"]


def test_internal_error_never_spoken(oms):
    leaked = ("I'm sorry, I can't offer a discount. Prices are fixed by the distributor. I've tried to note your "
              "request, but the system isn't accepting it right now. Is there anything else you'd like to add?")
    a = _verified(oms, leaked)
    a.session.language = "English"
    reply = a.respond("I want 5% discount on product.")
    assert "system" not in reply.lower() and reply.startswith("I'm sorry, I can't offer a discount.")
    assert reply.endswith("anything else you'd like to add?")


def test_name_from_transcript_not_used(oms):
    """'I am owner's son' was heard as 'Honour Sun'; the agent then said 'Honour ji'. Only 'ji'."""
    a = _verified(oms, "Okay Honour ji, last time you took 15 packs. Shall I send 13?")
    a.session.language = "English"
    reply = a.respond("I am Honour Sun.")
    assert "Honour" not in reply and reply.startswith("Okay ji,")
    b = _verified(oms, "ठीक है जी, धन्यवाद जी।")
    assert b.respond("ठीक है") == "ठीक है जी, धन्यवाद जी।"                                  # ordinary "ji" kept


@pytest.mark.parametrize("heard", ["Aa cheppandi", "Avunu cheppandi", "avunu", "sare", "ho", "haa", "aamaam",
                                   "sari", "howdu", "अवुनु", "हो"])
def test_regional_affirmatives_verify_shop(oms, heard):
    a = Agent("R003", oms, chat=scripted("ठीक है जी।", "సరే అండి."))   # 2nd: rewrite if the turn switched to Telugu
    a.opening()
    a.respond(heard)
    assert a.session.identity_verified


@pytest.mark.parametrize("heard", ["avunu", "sare", "ho", "aamaam", "howdu"])
def test_regional_yes_accepts_proposed_quantity(oms, heard):
    from app import tools
    s = Agent("R003", oms, chat=scripted()).session
    s.last_agent_text = "Last time 15 packs of Parachute Coconut Oil 500 ml. Shall I send 15 packs?"
    s.last_retailer_text = heard
    assert tools._YES.search(heard) and not tools._NO.search(heard)


@pytest.mark.parametrize("heard", ["ledu", "vaddu", "nako", "illai", "vendam", "beda"])
def test_regional_no_blocks_and_declines_suggestion(oms, heard):
    from app import tools
    a = _verified(oms, "ठीक है जी।")
    a._last_spoken = "पिछली बार आपने Parachute Coconut Oil 500 ml के 10 पैक लिए थे, भेज दूँ?"
    a.session.last_agent_text = a._last_spoken
    a.session.last_retailer_text = heard
    assert tools._NO.search(heard)
    assert not tools._requested(a.session, "P001")
    a.respond(heard)
    assert "P001" in a.session.declined


def test_wrong_number_is_not_a_complaint(oms):
    a = Agent("R003", oms, chat=scripted("माफ़ कीजिए जी, धन्यवाद।"))
    a.opening()
    a.respond("Sorry, wrong number.")                                    # one turn: stays Hindi
    assert not any(e["kind"] in ("complaint", "complaint_auto_logged") for e in a.session.events)
    assert not [t for t in oms.tasks(a.session.call_id) if t["kind"] == "complaint"]


def test_confirmation_starts_with_a_short_sentence(oms):
    from app import tools
    s = Agent("R003", oms, chat=scripted()).session
    assert tools.spoken_confirmation(s, "English") == "Your order is confirmed. Total 0 rupees. Thank you!"
    assert tools.spoken_confirmation(s, "Hindi") == "आपका ऑर्डर कन्फ़र्म हो गया है। कुल 0 रुपये। धन्यवाद जी!"


def test_complaint_logged_by_code_in_one_llm_round(oms):
    a = _verified(oms, "माफ़ कीजिए जी, sales representative आपसे संपर्क करेंगे। क्या आज ऑर्डर देना चाहेंगे?")
    calls_before = a.usage["llm_calls"]
    a.respond("pichli baar delivery mein 3 packet kam aaye")
    assert a.usage["llm_calls"] - calls_before == 1
    assert [t["kind"] for t in oms.tasks(a.session.call_id)].count("complaint") == 1
    assert "do not call log_complaint" in a.chat.seen[-1]["messages"][-1]["content"]


# --- 10 Dec (2): callback time, unsupported-language callback, no role echo ---------------------------------

@pytest.mark.parametrize("window,en,hi", [("15:00-17:00", "tomorrow around 4 PM", "कल शाम 4 बजे के आसपास"),
                                         ("10:00-12:00", "tomorrow around 11 AM", "कल सुबह 11 बजे के आसपास"),
                                         ("12:00-14:00", "tomorrow around 1 PM", "कल दोपहर 1 बजे के आसपास")])
def test_callback_suggestion_from_calling_window(window, en, hi):
    from app.recommend import callback_suggestion
    assert callback_suggestion(window) == {"English": en, "Hindi": hi}


def test_busy_turn_note_proposes_usual_time(oms):
    a = _verified(oms, "जी, कल शाम 4 बजे के आसपास कॉल करूँ, आपका usual टाइम?")
    a.respond("abhi busy hoon, baad mein call karo")
    assert "कल शाम 4 बजे के आसपास" in a.chat.seen[-1]["messages"][-1]["content"]           # R003: 15:00-17:00
    from app.recommend import context_card
    assert context_card("R003", True)["callback_suggestion"]["English"] == "tomorrow around 4 PM"


@pytest.mark.parametrize("text,lang", [("Telugu lo matladandi, Telugu mein baat karo", None),
                                       ("Can you speak Urdu?", "Urdu"), ("उर्दू में बात कीजिए", "Urdu"),
                                       ("తెలుగులో మాట్లాడండి", None), ("தமிழில் பேசுங்கள்", None),
                                       ("Parachute 10 bhejo", None), ("haan bolo", None)])
def test_unsupported_language_request_detected(text, lang):
    from app.language import requested_unsupported
    assert requested_unsupported(text) == lang


def test_unsupported_language_creates_human_callback_on_visit_list(oms):
    from app.insights import visit_list
    a = _verified(oms)
    reply = a.respond("Can you speak Urdu?")
    tasks = [t for t in oms.tasks(a.session.call_id) if t["kind"] == "language_callback"]
    assert len(tasks) == 1 and tasks[0]["language"] == "Urdu"
    assert ("Sorry" in reply or "माफ़" in reply) and ("Urdu" in reply or "उर्दू" in reply)
    assert "?" not in reply and a.ended and a.session.outcome == "CALLBACK"
    row = [v for v in visit_list(oms) if v["retailer_id"] == "R003"][0]
    assert "Call back in Urdu (human)" in row["reasons"]


def test_telugu_handoff_avunu_cheppandi_then_telugulo_matladandi(oms, monkeypatch):
    """When 'te' is disabled in ENABLED_LANGUAGES, R034 confirms with 'Avunu cheppandi', then asks
    'Telugulo matladandi': must hand off to human callback and end politely without English nagging."""
    from app import config
    from app.insights import visit_list
    monkeypatch.setattr(config, "ENABLED_LANGUAGES", ("hi", "en", "mr"))
    a = Agent("R034", oms, chat=scripted("Thank you! Calling to take your regular order. Is now a good time?"))
    a.opening()
    a.respond("Avunu cheppandi")
    assert a.session.identity_verified
    calls_before = a.usage["llm_calls"]
    reply = a.respond("Telugulo matladandi")
    assert a.usage["llm_calls"] == calls_before                                  # handled in code, no LLM nag
    assert "Sorry" in reply and "Telugu" in reply and "colleague" in reply
    assert "?" not in reply
    assert a.ended and a.session.outcome == "CALLBACK"
    row = [v for v in visit_list(oms) if v["retailer_id"] == "R034"][0]
    assert "Call back in Telugu (human)" in row["reasons"]


def test_role_not_echoed_back(oms):
    a = _verified(oms, "Thank you ji. I'm talking with the owner's daughter. Last time 15 packs of Saffola Oats. "
                       "Shall I send 13?")
    a.session.language = "English"
    reply = a.respond("I am the owner's daughter")
    assert "daughter" not in reply and reply.startswith("Thank you ji.") and reply.endswith("Shall I send 13?")


# --- Marathi (mr) support from data/marathi_lines.json -----------------------------------------------------

def test_marathi_retailer_starts_in_marathi_and_uses_json_greetings(oms):
    from app.language import marathi_lines
    mr = marathi_lines()
    a = Agent("R008", oms, chat=scripted("धन्यवाद जी!"))
    assert a.session.language == "Marathi" and a.preferred_language == "Marathi"
    assert a.opening() == mr["greeting"].format(shop="Patel General Store")
    b = Agent("R008", oms, chat=scripted("धन्यवाद जी!"), reason="missed_call")
    assert b.opening() == mr["missed_call_greeting"].format(shop="Patel General Store")
    a.respond("होय, बोलतोय")
    assert "[retailer is speaking Marathi: reply in Marathi] Write it in Devanagari script" in a.chat.seen[-1]["messages"][-1]["content"]


def test_marathi_code_written_lines_from_json(oms):
    from app import tools
    from app.agent import CLARIFY_NINE, FALLBACK_LINE, REPEAT_LINE, _language_handoff_line
    from app.language import marathi_lines
    mr = marathi_lines()
    a = Agent("R008", oms, chat=scripted())
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 10})
    rb = tools.spoken_read_back(a.session, "Marathi")
    assert rb.startswith(mr["readback_intro"]) and "एकूण 1,760 रुपये. ही ऑर्डर कन्फर्म करू का?" in rb
    tools.call_tool(a.session, "read_back_order", {})
    tools.call_tool(a.session, "confirm_order", {})
    conf = tools.spoken_confirmation(a.session, "Marathi")
    assert conf == "तुमची ऑर्डर कन्फर्म झाली. एकूण 1,760 रुपये. धन्यवाद जी!"      # short form
    assert "Parachute" not in conf
    assert REPEAT_LINE["Marathi"] == mr["say_again"]
    assert FALLBACK_LINE["Marathi"] == mr["all_providers_failed"]
    assert CLARIFY_NINE["Marathi"] == mr["no_or_nine"]
    assert _language_handoff_line("Telugu", "Marathi") == mr["unsupported_language_handoff"].format(language="Telugu")


@pytest.mark.parametrize("word", ["होय", "चालेल", "ठीक आहे", "बरोबर", "hoy", "chalel", "theek aahe", "barobar",
                                  "हा बोला.", "हो बोला"])
def test_marathi_yes_words_verify_and_accept(oms, word):
    from app import tools
    a = Agent("R008", oms, chat=scripted("ठीक आहे"))
    a.opening()
    a.respond(word)
    assert a.session.identity_verified
    if word not in ("हा बोला.", "हो बोला"):
        assert tools._YES.search(word) and not tools._NO.search(word)


def test_daha_does_not_match_ha_in_shop_check(oms):
    a = Agent("R008", oms, chat=scripted("हे Patel General Store च आहे ना जी?"))
    a.opening()
    a.respond("दहा")
    assert not a.session.identity_verified


@pytest.mark.parametrize("word", ["नाही", "नको", "नाय", "राहू दे", "nako", "nay", "rahu de"])
def test_marathi_no_words_block_and_decline(oms, word):
    from app import tools
    a = Agent("R008", oms, chat=scripted("ठीक आहे"))
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    a._last_spoken = "मागच्या वेळी तुम्ही Parachute Coconut Oil 500 ml चे 10 पॅक घेतले होते. यावेळी 10 पॅक पाठवू का?"
    a.session.last_agent_text = a._last_spoken
    a.session.last_retailer_text = word
    assert tools._NO.search(word) and not tools._requested(a.session, "P001")
    a.respond(word)
    assert "P001" in a.session.declined


def test_marathi_number_words_guard_and_ambiguous_nine(oms):
    from app import tools
    from app.language import marathi_lines
    a = Agent("R008", oms, chat=scripted("ठीक आहे"))
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    a.session.last_retailer_text = "Parachute Coconut Oil 500 ml चे दहा पॅक पाठवा"
    assert tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 12})["error"] == "quantity_mismatch"
    assert tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 10})["ok"]
    a.session.last_retailer_text = "I don't want anything else"
    assert tools._single_number(a.session.last_retailer_text) is None       # "don't" must not match "don"
    for nine in ("नऊ", "nau"):
        a._last_spoken = "मागच्या वेळी तुम्ही Saffola Gold 1 litre चे 8 पॅक घेतले होते. यावेळी 8 पॅक पाठवू का?"
        reply = a.respond(nine)
        assert reply == marathi_lines()["no_or_nine"]


@pytest.mark.parametrize("phrase", ["मराठीत बोला", "मराठीत बोलाल का", "marathit bola", "marathi madhe bola", "speak in marathi"])
def test_switch_to_marathi_and_existing_switches(phrase):
    from app.language import reply_language, requested_unsupported
    assert requested_unsupported(phrase) is None
    assert reply_language(phrase, "Hindi", "Hindi") == "Marathi"
    assert reply_language("Actually, let's talk in English please.", "Marathi", "Marathi") == "English"
    assert reply_language("Hindi mein baat kijiye.", "Marathi", "Marathi") == "Hindi"


# --- Telugu (te) support from data/telugu_lines.json -------------------------------------------------------

def test_telugu_retailer_starts_in_telugu_and_uses_json_greetings(oms):
    from app.language import telugu_lines
    te = telugu_lines()
    a = Agent("R034", oms, chat=scripted("ధన్యవాదాలు అండి!", "పోయిన సారి మీరు Parachute 11 ప్యాక్‌లు తీసుకున్నారు. పంపమంటారా?"))
    assert a.session.language == "Telugu" and a.preferred_language == "Telugu"
    assert a.opening() == te["greeting"].format(shop="Mahalaxmi Mart")
    b = Agent("R034", oms, chat=scripted("ధన్యవాదాలు అండి!"), reason="missed_call")
    assert b.opening() == te["missed_call_greeting"].format(shop="Mahalaxmi Mart")
    a.respond("అవును, చెప్పండి")
    assert "[retailer is speaking Telugu: reply in Telugu] Write it in Telugu script" in a.chat.seen[-1]["messages"][-1]["content"]


def test_telugu_code_written_lines_from_json(oms):
    from app import tools
    from app.agent import CLARIFY_NINE, FALLBACK_LINE, REPEAT_LINE, _language_handoff_line
    from app.language import telugu_lines
    te = telugu_lines()
    a = Agent("R034", oms, chat=scripted())
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 10})
    rb = tools.spoken_read_back(a.session, "Telugu")
    assert rb.startswith(te["readback_intro"]) and "మొత్తం 1,760 రూపాయలు. ఈ ఆర్డర్ కन्ఫర్మ్ చేయమంటారా?" not in rb
    assert "మొత్తం 1,760 రూపాయలు. ఈ ఆర్డర్ కన్ఫర్మ్ చేయమంటారా?" in rb
    tools.call_tool(a.session, "read_back_order", {})
    tools.call_tool(a.session, "confirm_order", {})
    conf = tools.spoken_confirmation(a.session, "Telugu")
    assert conf == "మీ ఆర్డర్ కన్ఫర్మ్ అయింది. మొత్తం 1,760 రూపాయలు. ధన్యవాదాలు అండి!"
    assert REPEAT_LINE["Telugu"] == te["say_again"]
    assert FALLBACK_LINE["Telugu"] == te["all_providers_failed"]
    assert CLARIFY_NINE["Telugu"] == te["no_or_nine"]
    assert _language_handoff_line("Tamil", "Telugu") == te["unsupported_language_handoff"].format(language="Tamil")


@pytest.mark.parametrize("word", ["అవును", "సరే", "అలాగే", "ఓకే", "హా", "పంపండి",
                                  "avunu", "sare", "alage", "okay", "haa", "pampandi"])
def test_telugu_yes_words_verify_and_accept(oms, word):
    from app import tools
    a = Agent("R034", oms, chat=scripted("సరే అండి"))
    a.opening()
    a.respond(word)
    assert a.session.identity_verified
    assert tools._YES.search(word) and not tools._NO.search(word) and not tools._DONT_KNOW.search(word)


@pytest.mark.parametrize("word", ["చెప్పండి", "చెప్పండి అండి", "cheppandi", "aa cheppandi"])
def test_telugu_go_ahead_words_only_at_shop_check_and_permission(oms, word):
    from app import tools
    a = Agent("R034", oms, chat=scripted("ధన్యవాదాలు అండి!", "పోయిన సారి మీరు Parachute 11 ప్యాక్‌లు తీసుకున్నారు. పంపమంటారా?"))
    a.opening()
    a.respond(word)
    assert a.session.identity_verified
    a.respond(word)
    assert "listening, not ordering" in a.chat.seen[-1]["messages"][-1]["content"]
    # Must NOT count as yes to a product suggestion or order read-back
    a.session.last_agent_text = "పోయిన సారి మీరు Parachute Coconut Oil 500 ml 11 ప్యాక్‌లు తీసుకున్నారు. ఈసారి 11 ప్యాక్‌లు పంపమంటారా?"
    a.session.last_retailer_text = word
    assert not tools._requested(a.session, "P001")
    tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 10})
    a.session.last_agent_text = tools.spoken_read_back(a.session, "Telugu")
    a.session.last_retailer_text = word
    assert not tools._spoken_read_back_ok(a.session)


@pytest.mark.parametrize("word", ["లేదు", "వద్దు", "వద్దండి", "అక్కర్లేదు", "ledu", "vaddu", "vaddandi", "akkarledu"])
def test_telugu_no_words_block_and_decline(oms, word):
    from app import tools
    a = Agent("R034", oms, chat=scripted("సరే అండి"))
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    a._last_spoken = "పోయిన సారి మీరు Parachute Coconut Oil 500 ml 11 ప్యాక్‌లు తీసుకున్నారు. ఈసారి 11 ప్యాక్‌లు పంపమంటారా?"
    a.session.last_agent_text = a._last_spoken
    a.session.last_retailer_text = word
    assert tools._NO.search(word) and not tools._requested(a.session, "P001")
    a.respond(word)
    assert "P001" in a.session.declined


@pytest.mark.parametrize("word", ["తెలియదు", "teliyadu"])
def test_telugu_dont_know_blocks_yes(oms, word):
    from app import tools
    a = Agent("R034", oms, chat=scripted("సరే"))
    a.opening()
    a.respond(word)
    assert not a.session.identity_verified
    a.session.identity_verified = True
    a.session.last_agent_text = "పోయిన సారి మీరు Parachute Coconut Oil 500 ml 11 ప్యాక్‌లు తీసుకున్నారు. పంపమంటారా?"
    a.session.last_retailer_text = word
    assert not tools._requested(a.session, "P001")


def test_telugu_number_words_guard_and_yes_plus_number(oms):
    from app import tools
    a = Agent("R034", oms, chat=scripted("సరే అండి"))
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    a.session.last_retailer_text = "Parachute Coconut Oil 500 ml ఇరవై ఐదు ప్యాక్‌లు పంపండి"
    assert tools._single_number(a.session.last_retailer_text) == "25"
    assert tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 10})["error"] == "quantity_mismatch"
    assert tools.call_tool(a.session, "add_item", {"sku_id": "P001", "quantity": 25})["ok"]
    # Clear yes + digits works in Telugu even if another clause contains "లేదు"
    a.session.last_agent_text = "పోయిన సారి మీరు Saffola Peanut Butter 340 g 7 ప్యాక్‌లు తీసుకున్నారు. పంపమంటారా?"
    a.session.last_retailer_text = "అవును, 11 ప్యాక్‌లు పంపండి. డిస్కౌంట్ లేదు అన్నా పర్వాలేదు."
    assert tools._requested(a.session, "P020")


@pytest.mark.parametrize("phrase", ["తెలుగులో మాట్లాడండి", "తెలుగులో చెప్పండి", "telugulo matladandi",
                                    "telugu lo matladandi", "telugulo cheppandi", "speak in telugu"])
def test_switch_to_telugu_and_other_languages(phrase):
    from app.language import mismatch, reply_language, requested_unsupported
    assert requested_unsupported(phrase) is None
    assert reply_language(phrase, "Hindi", "Hindi") == "Telugu"
    assert reply_language("Actually, let's talk in English please.", "Telugu", "Telugu") == "English"
    assert reply_language("Hindi mein baat kijiye.", "Telugu", "Telugu") == "Hindi"
    assert reply_language("मराठीत बोला", "Telugu", "Telugu") == "Marathi"
    assert mismatch("Please confirm Parachute 500 ml 10 packs.", "Telugu")
    assert not mismatch("మీ ఆర్డర్: Parachute 500 ml, 10 ప్యాక్‌లు.", "Telugu")


# --- 10 Dec (3): switch phrases in any script; Hindi->English, Marathi->Hindi, English yes in Hindi -----------------------------

@pytest.mark.parametrize("phrase,current,expected", [
    ("कॅन यू टॉक इन इंग्लिश", "Hindi", "English"),            # English request transliterated to Devanagari
    ("can you talk in english", "Hindi", "English"),
    ("Can you talk in English?", "Marathi", "English"),
    ("हिंदी में बात करो", "English", "Hindi"),
    ("hindilo matladandi", "Telugu", "Hindi"),
    ("मराठीत बोला", "Hindi", "Marathi"),
    ("मराठी में बात करो", "Hindi", "Marathi"),
    ("telugulo matladandi", "Hindi", "Telugu"),
    ("तेलुगु में बात करो", "Hindi", "Telugu"),                  # Telugu request heard by hi-IN STT
    ("ఇంగ్లీష్‌లో మాట్లాడండి", "Telugu", "English"),
    ("Hindi mein nahi, English mein bolo", "Hindi", "English"),
    ("mujhe English nahi aati", "Hindi", "Hindi"),               # not a request
    ("इंग्लिश नहीं आती, हिंदी में बोलो", "Hindi", "Hindi"),
])
def test_switch_phrases_in_any_script(phrase, current, expected):
    from app.language import reply_language
    assert reply_language(phrase, current, current) == expected


def test_hindi_to_english_switch_then_send_twelve_packs_is_12(oms):
    from app.tools import call_tool
    chat = scripted(
        "Sure. Last time you took 12 packs of Parachute Coconut Oil 500 ml. Shall I send 12 again?",
        [call("add_item", sku_id="P001", quantity=15)],          # wrong number: code must refuse it
        [call("add_item", sku_id="P001", quantity=12)], "Added 12 packs. Anything else?",
    )
    a = Agent("R003", oms, chat=chat)
    call_tool(a.session, "verify_identity", {"confirmed": True})
    a.respond("can you talk in english", stt_language="en-IN", confidence=0.98)
    assert a.session.language == "English"
    reply = a.respond("send twelve packs", stt_language="en-IN", confidence=0.97)
    assert a.session.language == "English" and "Added 12" in reply
    assert a.session.order.lines["P001"] == 12
    assert any(e["kind"] == "order_rejected" and e.get("error") == "quantity_mismatch" for e in a.session.events)


def test_marathi_to_hindi_switch_sticks(oms):
    a = Agent("R008", oms, chat=scripted("ठीक है जी, हिंदी में बात करते हैं।", "जी, बताइए।", "ठीक है जी।"))
    a.respond("हिंदी में बात करो", stt_language="hi-IN", confidence=0.99)
    assert a.session.language == "Hindi"
    a.respond("हाँ जी, बारह पैक भेज दो", stt_language="hi-IN", confidence=0.99)   # stays Hindi
    assert a.session.language == "Hindi"
    a.respond("haan bhai theek hai bhej do")                     # nor a Hinglish one
    assert a.session.language == "Hindi"
    assert "reply in Hindi]" in a.chat.seen[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("yes", ["yes", "Yes.", "येस"])
def test_english_yes_accepted_in_hindi_call(oms, yes):
    from app.tools import call_tool
    chat = scripted([call("add_item", sku_id="P001", quantity=12)], "12 पैक जोड़ दिए। और कुछ?")
    a = Agent("R003", oms, chat=chat)
    call_tool(a.session, "verify_identity", {"confirmed": True})
    a._last_spoken = "पिछली बार आपने Parachute Coconut Oil 500 ml के 12 पैक लिए थे, इस बार भी 12 भेज दूँ?"
    a.respond(yes)
    assert a.session.language == "Hindi"                         # one-word "yes" never switches
    assert a.session.order.lines["P001"] == 12    # and counts as a yes for the proposed item


def test_english_yes_confirms_read_back_in_hindi_call(oms):
    from app.tools import call_tool
    chat = scripted([call("confirm_order")])        # "bas itna hi" finalizes in code: read-back without the LLM
    a = Agent("R003", oms, chat=chat)
    s = a.session
    call_tool(s, "verify_identity", {"confirmed": True})
    s.last_retailer_text = "Parachute 500 ml 12 bhej do"
    call_tool(s, "add_item", {"sku_id": "P001", "quantity": 12})
    rb = a.respond("bas itna hi")
    assert rb.startswith("आपका ऑर्डर:")
    done = a.respond("Yes")
    assert a.session.language == "Hindi" and a.session.outcome == "ORDER_PLACED", done
