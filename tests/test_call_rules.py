"""Telugu test call (10 Dec, R033) fixes: finalize, latency logging, one yes/no question, price objection."""
import pytest

from app import language, tools
from app.agent import Agent, confirm_question, finalize_intent
from app.data import get_store
from app.insights import visit_list
from app.oms import OMS
from tests.test_agent import call, scripted

TE = language.telugu_lines()


@pytest.fixture
def oms(tmp_path):
    return OMS(tmp_path / "oms.sqlite3")


def _telugu_call_with_one_item(oms, chat=None):
    a = Agent("R033", oms, chat=chat or scripted())                        # any LLM call fails the test
    s = a.session
    tools.call_tool(s, "verify_identity", {"confirmed": True})
    s.last_retailer_text = "Parachute 200 ml 19 పంపండి"
    tools.call_tool(s, "add_item", {"sku_id": "P002", "quantity": 19})
    return a


# ---------------------------------------------------------------- 1. finalize is a hard rule
@pytest.mark.parametrize("said", ["అక్కర్లేదు, ఈ ఆర్డర్ని ఫైనలైజ్ చేయండి.", "ఆర్డర్ ఫైనలైజ్ చేయండి.", "అంతే",
                                  "చాలు", "ఇంకేమీ వద్దు", "bas itna hi", "final karo", "बस", "एवढंच", "that's all",
                                  "nothing else", "Finalize the order"])
def test_finalize_skips_due_items_and_cross_sell_and_reads_back(oms, said):
    a = _telugu_call_with_one_item(oms)
    a._last_spoken = "పోయిన సారి Set Wet Deodorant 150 ml 16 ప్యాక్లు తీసుకున్నారు. ఈసారి కూడా 16 ప్యాక్లు పంపమంటారా?"
    reply = a.respond(said)
    s = a.session
    assert reply.startswith(TE["readback_intro"]) or reply.startswith("आपका ऑर्डर") or reply.startswith("Your order")
    assert s.order.state == "READ_BACK" and s.cross_sell_offered and not s.cross_sell
    assert any(e["kind"] == "cross_sell_skipped" for e in s.events)
    assert a.usage["llm_calls"] == 0                                       # no LLM: instant


def test_test_call_sequence_no_livon_no_cross_sell(oms):
    """The exact test-call turn: a no to Set Wet + finalize. Before: Livon Serum offered, then a cross-sell."""
    a = _telugu_call_with_one_item(oms)
    a._last_spoken = "పోయిన సారి Set Wet Deodorant 150 ml 16 ప్యాక్లు తీసుకున్నారు. ఈసారి కూడా 16 ప్యాక్లు పంపమంటారా?"
    reply = a.respond("అక్కర్లేదు, ఈ ఆర్డర్ని ఫైనలైజ్ చేయండి.")
    assert "Livon" not in reply and "ట్రై" not in reply
    assert "P015" in a.session.declined                                     # the Set Wet "no" is remembered
    done = a.respond("ఆర్డర్ ఫైనలైజ్ చేయండి.")                              # after the read-back: confirms
    assert a.session.outcome == "ORDER_PLACED" and done == tools.spoken_confirmation(a.session, "Telugu")


@pytest.mark.parametrize("said,expected", [
    ("bas 5 bhej do", False),                        # "just send 5": a quantity, not finalize
    ("Parachute 500 ml bhi chahiye, bas", False),    # names a product
    ("bas itna hi", True), ("చాలు", True), ("finalize", True),
])
def test_finalize_intent(said, expected):
    assert finalize_intent(said, get_store()) is expected


def test_finalize_with_empty_order_goes_to_llm(oms):
    a = Agent("R033", oms, chat=scripted("సరే అండి, ధన్యవాదాలు."))
    tools.call_tool(a.session, "verify_identity", {"confirmed": True})
    a.respond("చాలు")
    assert a.usage["llm_calls"] == 1


# ---------------------------------------------------------------- 2. latency logging
def test_turn_stats_logged_every_turn(oms):
    a = Agent("R033", oms, chat=scripted("సరే అండి."))
    a.respond("సరే")
    st = [e for e in a.session.events if e["kind"] == "turn_stats"][-1]
    assert st["llm_calls"] == 1 and st["rewrite_fired"] is False and st["models"] == ["fake"]


def test_wrong_script_rewrite_at_most_once_per_turn(oms):
    a = Agent("R033", oms, chat=scripted("Okay, shall I send 16 packs of Set Wet?", "Sure, 16 packs?"))
    a.session.language = "Telugu"
    a.respond("సరే, చెప్పండి")
    st = [e for e in a.session.events if e["kind"] == "turn_stats"][-1]
    assert st["rewrite_fired"] is True and st["llm_calls"] == 2              # reply + ONE rewrite, never more
    assert a._rewrite_in("Telugu", "still English") == "still English"       # a second attempt is refused


# ---------------------------------------------------------------- 3. one yes/no question after a discount refusal
def test_discount_at_read_back_asks_only_confirm(oms):
    a = _telugu_call_with_one_item(oms)
    a.respond("చాలు")                                                       # read-back
    reply = a.respond("ఏదైనా డిస్కౌంట్ లభిస్తుందా?")
    assert reply == f"{TE['discount_refusal']} ఈ ఆర్డర్ కన్ఫర్మ్ చేయమంటారా?"
    assert "లేక" not in reply and reply.count("?") == 1
    assert confirm_question("Telugu") == "ఈ ఆర్డర్ కన్ఫర్మ్ చేయమంటారా?"


# ---------------------------------------------------------------- 4. price objection close
@pytest.mark.parametrize("decline", ["డిస్కౌంట్ వచ్చిన తర్వాతే తీసుకుంటాను.", "లేదు.", "అక్కర్లేదు"])
def test_price_objection_closes_with_followup_task(oms, decline):
    a = _telugu_call_with_one_item(oms)
    a.respond("చాలు")
    a.respond("ఏదైనా డిస్కౌంట్ లభిస్తుందా?")
    reply = a.respond(decline)
    s = a.session
    assert s.outcome == "DECLINED_PRICE" and a.ended and not s.order_id
    assert reply == "మీ రిక్వెస్ట్ నోట్ చేసుకున్నాను. మా సేల్స్ ప్రతినిధి త్వరలో మీకు కాల్ చేస్తారు. ధన్యవాదాలు అండి, మీ రోజు బాగుండాలి!"
    [task] = [t for t in oms.tasks(s.call_id) if t["kind"] == "discount_followup"]
    assert task["reason"] == "Discount request: follow up"
    row = [v for v in visit_list(oms) if v["retailer_id"] == "R033"][0]
    assert "Discount request: follow up" in row["reasons"]


def test_yes_after_discount_refusal_confirms_normally(oms):
    a = _telugu_call_with_one_item(oms, chat=scripted([call("confirm_order")]))
    a.respond("చాలు")
    a.respond("ఏదైనా డిస్కౌంట్ లభిస్తుందా?")
    a.respond("సరే, కన్ఫర్మ్ చేయండి")
    assert a.session.outcome != "DECLINED_PRICE"


def test_hindi_price_objection(oms):
    a = Agent("R003", oms, chat=scripted())
    s = a.session
    tools.call_tool(s, "verify_identity", {"confirmed": True})
    s.last_retailer_text = "Parachute 500 ml 10 bhej do"
    tools.call_tool(s, "add_item", {"sku_id": "P001", "quantity": 10})
    a.respond("bas itna hi")
    assert a.respond("discount milega?").endswith("यह ऑर्डर कन्फ़र्म कर दूँ?")
    a.respond("nahi, discount ke bina nahi lunga")
    assert s.outcome == "DECLINED_PRICE"


# ---------------------------------------------------------------- 5. Telugu goodbye
def test_telugu_goodbye_line_and_style_guide(oms):
    assert TE["goodbye"] == "ధన్యవాదాలు అండి, మీ రోజు బాగుండాలి!"
    a = Agent("R033", oms, chat=scripted("సరే అండి."))
    a.respond("సరే")
    assert 'goodbye="ధన్యవాదాలు అండి, మీ రోజు బాగుండాలి!"' in a.chat.seen[-1]["messages"][-1]["content"]
