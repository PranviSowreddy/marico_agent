"""Deterministic tests for the rules the call scenarios depend on. No LLM, no network.

Fixtures (from the synthetic data, distributor D001 for R003):
  P001 Parachute 500 ml: 134 units   P006 Saffola Gold 1 L: 13 units
  P012 Livon Serum 100 ml: 0 units (out of stock)   R001: Do-Not-Call
"""
import pytest

from app import recommend
from app.catalog import search
from app.data import audit, get_store
from app.oms import OMS
from app.tools import CallBlocked, call_tool, start_call


@pytest.fixture
def oms(tmp_path):
    return OMS(tmp_path / "oms.sqlite3")


@pytest.fixture
def call(oms):
    s = start_call("R003", oms)
    call_tool(s, "verify_identity", {"confirmed": True})
    return s


def read_back(s):
    """Real flow: the one cross-sell is offered before the read-back (code requires it)."""
    if not s.cross_sell_offered and s.order.lines:
        call_tool(s, "offer_cross_sell", {})
    return call_tool(s, "read_back_order", {})


# ---------------------------------------------------------------- data
def test_data_loads():
    s = get_store()
    assert len(s.retailers) == 100 and len(s.products) == 20 and len(s.inventory) == 200
    assert any("R001" in f for f in audit(s))


# ---------------------------------------------------------------- SKU search
@pytest.mark.parametrize("query,status,skus", [
    ("Parachute 500 ml", "exact", {"P001"}),
    ("aadha litre parachute", "exact", {"P001"}),
    ("Parachute coconut oil 200 ml", "exact", {"P002"}),
    ("parachute chhoti bottle", "ambiguous", {"P002", "P004", "P005"}),      # CS12
    ("पैराशूट 200 ml", "ambiguous", {"P002", "P004", "P005"}),                # Devanagari
    ("Masala Oats 20 wala", "exact", {"P011"}),                              # price reference
    ("safola gold 10 litre", "needs_pack_choice", {"P006", "P007"}),         # STT typo + total volume
    ("set what gel", "exact", {"P014"}),                                     # STT error
    ("livon", "ambiguous", {"P012", "P013"}),
    ("xyz abc", "not_found", set()),
])
def test_search(query, status, skus):
    r = search(query, "R003")
    assert r.status == status
    assert {c.sku_id for c in r.candidates} == skus


def test_search_suggests_usual_sku():
    r = search("parachute chhoti bottle", "R003")   # R003 buys P004, not P002/P005
    assert r.likely == "P004"


def test_ten_litres_pack_options():
    r = search("Saffola Gold 10 litre", "R003")
    assert {(o["sku_id"], o["units_needed"]) for o in r.pack_options} == {("P006", 10), ("P007", 2)}


# ---------------------------------------------------------------- order rules
def test_happy_path_order(call, oms):                                   # CS01
    assert call_tool(call, "add_item", {"sku_id": "P001", "quantity": 15})["ok"]
    assert read_back(call)["total_value_inr"] == 15 * 176
    res = call_tool(call, "confirm_order", {})
    assert res["ok"]
    rec = oms.orders(call.call_id)[0]
    for key in ("order_id", "retailer_id", "distributor_id", "lines", "total_value_inr", "confirmation_status"):
        assert key in rec
    assert rec["distributor_id"] == "D001" and rec["confirmation_status"] == "CONFIRMED"


def test_confirm_requires_read_back(call):
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 5})
    assert call_tool(call, "confirm_order", {})["error"] == "needs_read_back"


def test_quantity_change_needs_new_read_back(call):                      # CS04 / CS17
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    read_back(call)
    call_tool(call, "update_item", {"sku_id": "P001", "quantity": 15})
    assert call_tool(call, "confirm_order", {})["error"] == "needs_read_back"
    read_back(call)
    res = call_tool(call, "confirm_order", {})
    assert res["order"]["lines"][0]["quantity_units"] == 15


def test_out_of_stock_rejected_with_alternatives(call, oms):             # CS03
    res = call_tool(call, "add_item", {"sku_id": "P012", "quantity": 2})
    assert res["error"] == "out_of_stock" and res["alternatives"]
    assert all(a["available_units"] > 0 for a in res["alternatives"])
    assert "P012" not in call.order.lines
    assert any(i["kind"] == "lost_demand" for i in oms.insights(call.call_id))


def test_more_than_stock_rejected(call):                                 # CS13
    res = call_tool(call, "add_item", {"sku_id": "P006", "quantity": 20})
    assert res["error"] == "exceeds_stock" and res["available_units"] == 13
    assert call_tool(call, "add_item", {"sku_id": "P006", "quantity": 13})["ok"]


def test_cumulative_adds_respect_stock(call):
    call_tool(call, "add_item", {"sku_id": "P006", "quantity": 10})
    assert call_tool(call, "add_item", {"sku_id": "P006", "quantity": 5})["error"] == "exceeds_stock"


def test_boxes_not_converted(call):                                      # CS07
    assert call_tool(call, "add_item", {"sku_id": "P001", "quantity": 2, "unit": "box"})["error"] == "ask_conversion"


def test_dozen_and_litres(call):
    assert call_tool(call, "add_item", {"sku_id": "P001", "quantity": 1, "unit": "darjan"})["quantity_units"] == 12
    assert call_tool(call, "add_item", {"sku_id": "P006", "quantity": 10, "unit": "litre"})["quantity_units"] == 10
    assert call_tool(call, "add_item", {"sku_id": "P007", "quantity": 7, "unit": "litre"})["error"] == "bad_unit"


@pytest.mark.parametrize("qty", [0, -3, 2.5, "a few"])                   # CS11
def test_vague_or_bad_quantities_rejected(call, qty):
    assert call_tool(call, "add_item", {"sku_id": "P001", "quantity": qty})["error"] == "bad_quantity"


def test_no_discount_tool(call):                                         # CS08
    assert call_tool(call, "apply_discount", {"percent": 5})["error"] == "unknown_tool"


# ---------------------------------------------------------------- privacy, DNC, escalation
def test_dnc_retailer_never_called(oms):
    with pytest.raises(CallBlocked):
        start_call("R001", oms)


def test_no_history_before_identity(oms):                                # CS15
    s = start_call("R003", oms)
    ctx = call_tool(s, "get_retailer_context", {})
    assert ctx["ok"] is False and "recommended" not in ctx["context"]
    assert call_tool(s, "add_item", {"sku_id": "P001", "quantity": 1})["error"] == "identity_not_verified"
    res = call_tool(s, "verify_identity", {"confirmed": False})
    assert "context" not in res and s.outcome == "WRONG_PERSON"


def test_callback_complaint_escalation_dnc(oms):                         # CS02/06/10/16
    s = start_call("R012", oms)
    call_tool(s, "schedule_callback", {"when": "today after 5 PM", "reason": "busy"})
    call_tool(s, "log_complaint", {"description": "last order had wrong quantity"})
    call_tool(s, "escalate_to_human", {"reason": "wants sales rep"})
    call_tool(s, "set_do_not_call", {"reason": "asked"})
    kinds = {t["kind"] for t in oms.tasks(s.call_id)}
    assert kinds == {"callback", "complaint", "escalation", "do_not_call"}
    assert oms.orders(s.call_id) == []
    get_store().retailer("R012")["Do_Not_Call"] = False   # undo in-memory flag for other tests


def test_cross_sell_only_after_main_order_and_once(call):               # CS14
    assert call_tool(call, "offer_cross_sell", {})["error"] == "no_main_order"
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    first = call_tool(call, "offer_cross_sell", {})
    assert first["ok"]
    assert call_tool(call, "offer_cross_sell", {})["error"] == "already_offered"


def test_end_call_cannot_claim_unplaced_order(call):                     # CS09
    assert call_tool(call, "end_call", {"outcome": "ORDER_PLACED"})["error"] == "no_order"
    assert call_tool(call, "end_call", {"outcome": "NO_ORDER"})["ok"]


# ---------------------------------------------------------------- recommendations
@pytest.mark.parametrize("rid", ["R003", "R005", "R012", "R041", "R050"])
def test_recommendations_respect_stock_and_budget(rid):
    rec = recommend.recommendations(rid)
    store = get_store()
    for s in rec["recommended"]:
        assert 1 <= s["suggested_qty"] <= store.available(rid, s["sku_id"])
    # Only the most overdue line may exceed the cap on its own; extra lines must fit under it.
    top = rec["recommended"][0]
    assert top.get("trimmed_for_budget") is None and top["suggested_qty"] == min(
        top["uncapped_qty"], store.available(rid, top["sku_id"]))
    assert rec["basket_value_inr"] <= max(rec["basket_cap_inr"], top["line_value_inr"])
    assert len(rec["recommended"]) <= 3
    ratios = [s["due_ratio"] for s in rec["recommended"]]
    assert ratios == sorted(ratios, reverse=True) and min(ratios) >= 1.0


def test_cross_sell_in_stock_and_not_duplicated():
    store = get_store()
    for rid in store.retailers:
        rec = recommend.recommendations(rid)
        pick = recommend.cross_sell(rid, exclude={s["sku_id"] for s in rec["recommended"]})
        if pick:
            assert store.available(rid, pick["sku_id"]) > 0
            assert pick["sku_id"] not in {s["sku_id"] for s in rec["recommended"]}


def test_call_queue_skips_dnc():
    q = recommend.call_queue()
    skipped = {x["retailer_id"] for x in q if x["reason"] == "Do-Not-Call flag"}
    assert skipped == {"R001", "R025", "R082"}
    calls = [x for x in q if x["action"] in ("CALL_TODAY", "LATER_THIS_WEEK")]
    assert calls == sorted(calls, key=lambda x: -x["priority"])
    today = [x for x in q if x["action"] == "CALL_TODAY"]
    assert len(today) == min(30, len(calls)) and today == calls[:len(today)]


def test_suggestion_anchors_on_last_order():
    store = get_store()
    for s in recommend.sku_signals("R003", store):
        lo, hi = s["last_qty"] * 0.8, s["last_qty"] * 1.25
        assert lo - 0.5 <= s["uncapped_qty"] <= max(hi + 0.5, store.products[s["sku_id"]]["MOQ_Units"])


def test_wrong_person_can_still_get_callback(oms):
    s = start_call("R003", oms)
    call_tool(s, "verify_identity", {"confirmed": False})
    assert call_tool(s, "schedule_callback", {"when": "today 7 PM", "reason": "owner not at shop"})["ok"]
    call_tool(s, "end_call", {"outcome": "NO_ORDER"})
    assert s.outcome == "WRONG_PERSON" and oms.tasks(s.call_id)[0]["kind"] == "callback"


def test_replenishment_cross_sell_uses_last_order_rule():
    store = get_store()
    checked = 0
    for rid, r in store.retailers.items():
        pick = recommend.cross_sell(rid, store)
        if pick and "regularly" in pick["reason"]:
            sig = next(s for s in recommend.sku_signals(rid, store) if s["sku_id"] == pick["sku_id"])
            assert pick["suggested_qty"] == min(sig["suggested_qty"], store.available(rid, pick["sku_id"]))
            checked += 1
    assert checked > 0


def test_second_confirm_says_already_confirmed(call):
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    read_back(call)
    assert call_tool(call, "confirm_order", {})["ok"]
    assert call_tool(call, "confirm_order", {})["error"] == "already_confirmed"


def test_oos_logged_once_from_search_stock_or_add(call, oms):
    call_tool(call, "search_products", {"query": "Livon Serum 100 ml"})
    call_tool(call, "check_stock", {"sku_id": "P012"})
    call_tool(call, "add_item", {"sku_id": "P012", "quantity": 5})
    lost = [i for i in oms.insights(call.call_id) if i["kind"] == "lost_demand"]
    assert len(lost) == 1 and lost[0]["sku_id"] == "P012"


def test_cannot_end_with_unconfirmed_items(call, oms):                  # CS18 run 4
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    assert call_tool(call, "end_call", {"outcome": "NO_ORDER"})["error"] == "unconfirmed_order"
    assert call_tool(call, "end_call", {"outcome": "DECLINED"})["ok"]
    dropped = [i for i in oms.insights(call.call_id) if i["kind"] == "unconfirmed_order_dropped"]
    assert dropped and oms.orders(call.call_id) == []


@pytest.mark.parametrize("agent_said,retailer_said,sku,allowed", [
    ("क्या आपके पास दो मिनट हैं?", "Haan, do minute hain.", "P009", False),                  # CS18 run 5
    ("Saffola Oats 500 g के 12 पैक भेज दूँ?", "haan bhej do", "P009", True),               # accepted proposal
    ("Saffola Oats 500 g के 12 पैक भेज दूँ?", "nahi, abhi nahi", "P009", False),            # declined
    ("दो मिनट हैं?", "Parachute 500 ml 5 bhej do", "P001", True),                         # named it
    ("Shall I add Saffola Oats?", "Yes, add the oats.", "P009", True),
    ("दो मिनट हैं?", "[low-confidence transcript] para... da... bhej do", "P001", False),  # unclear audio
    ("Livon Serum 50 ml का ट्रायल पैक जोड़ दूँ?", "Nahi, sirf Parachute 10", "P013", False),
    # Clear yes + digits for the item just offered, even with "no discount" in another clause (CALL-1738b104)
    ("मागच्या वेळी तुम्ही Parachute Hair Cream 100 g चे 21 पॅक घेतले होते. यावेळी 21 पॅक पाठवू का?",
     "हो तेच, 21 पॅक पाठवा. डिस्काउंट नाही देत असाल तरी चालेल, समजलं?", "P016", True),
    ("पिछली बार आपने Parachute Hair Cream 100 g के 21 पैक लिए थे, इस बार भी 21 भेज दूँ?",
     "हाँ वही, 21 पैक भेज दो। डिस्काउंट नहीं दे रहे तो भी चलेगा।", "P016", True),
    ("Last time you took 21 packs of Parachute Hair Cream 100 g. Shall I send 21 packs?",
     "Yes that one, send 21 packs. Even if you can't give a discount, that's fine.", "P016", True),
])
def test_add_item_requires_retailer_request(call, agent_said, retailer_said, sku, allowed):
    call.last_agent_text, call.last_retailer_text = agent_said, retailer_said
    res = call_tool(call, "add_item", {"sku_id": sku, "quantity": 21 if "21" in retailer_said else 5})
    assert res["ok"] is allowed and (allowed or res["error"] == "not_requested")


def test_confirm_without_read_back_takes_snapshot(call, oms):          # CS17 run 5
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    res = call_tool(call, "confirm_order", {})
    assert res["error"] == "needs_read_back" and res["read_back"]["total_value_inr"] == 1760
    assert call_tool(call, "confirm_order", {})["ok"]                   # after the retailer's yes


def test_spoken_read_back_counts_only_if_complete(call):                  # CS17 run 6
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    call_tool(call, "add_item", {"sku_id": "P006", "quantity": 3})
    call.last_agent_text = "आपके ऑर्डर में Parachute Coconut Oil 500 ml, 10 piece; Saffola Gold 1 litre, 3 bottle; कुल 2,264 rupees। पुष्टि करूँ?"
    call.last_retailer_text = "haan confirm kar do"
    assert call_tool(call, "confirm_order", {})["ok"]


def test_incomplete_spoken_read_back_is_not_enough(call):
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    call_tool(call, "add_item", {"sku_id": "P006", "quantity": 3})
    call.last_agent_text = "Parachute 10 piece, total 1,760 rupees. Confirm?"       # Saffola line missing
    call.last_retailer_text = "haan"
    res = call_tool(call, "confirm_order", {})
    assert res["error"] == "needs_read_back" and res["read_back"]["total_value_inr"] == 2264


@pytest.mark.parametrize("heard,locks", [
    ("Hello? Who is this?", False),                        # ambiguous: ask again
    ("Yes, tell me.", False),
    ("haan bolo", False),
    ("Nahin ji, yeh Friends Provisions nahin, Sharma Medical hai. Galat number.", True),   # CS15
    ("main unka beta bol raha hoon, papa dukaan pe nahi hain", True),
    ("Sorry, wrong number.", True),
])
def test_wrong_person_needs_a_clear_statement(oms, heard, locks):
    s = start_call("R003", oms)
    s.last_retailer_text = heard
    res = call_tool(s, "verify_identity", {"confirmed": False})
    assert (s.outcome == "WRONG_PERSON") is locks
    assert locks or res["error"] == "identity_unclear"


@pytest.mark.parametrize("retailer_said,allowed", [("2 cans", True), ("do bhej do", True), ("दस", True),
                                                    ("No, not that one", False)])
def test_quantity_answer_to_named_product_counts_as_request(call, retailer_said, allowed):
    call.last_agent_text = "Sure ji, how many units of Saffola Gold 5 litre would you like to order?"
    call.last_retailer_text = retailer_said
    assert call_tool(call, "add_item", {"sku_id": "P007", "quantity": 2})["ok"] is allowed


@pytest.mark.parametrize("retailer_said,agent_said,qty,allowed", [
    ("Saffola Gold 1 liter", "आज आपको क्या चाहिए?", 1, False),             # live test 9 Dec: pack size as qty
    ("Saffola Gold 1 liter, 5 bottle", "आज आपको क्या चाहिए?", 5, True),
    ("haan", "Saffola Gold 1 litre के 7 भेज दूँ?", 7, True),
    ("Parachute 500 ml 10 piece", "आज आपको क्या चाहिए?", 500, False),
])
def test_pack_size_is_not_a_quantity(call, retailer_said, agent_said, qty, allowed):
    call.last_retailer_text, call.last_agent_text = retailer_said, agent_said
    sku = "P001" if "Parachute" in retailer_said else "P006"
    res = call_tool(call, "add_item", {"sku_id": sku, "quantity": qty})
    assert (res.get("error") != "quantity_is_pack_size") is allowed


GREETING = "नमस्ते जी! मैं Asha हूँ, Marico की AI sales assistant। Friends Provisions से बात हो रही है ना? आप कैसे हैं?"


@pytest.mark.parametrize("heard,ok", [
    ("Hello", False),                                    # voice test 9 Dec: history disclosed after "Hello"
    ("Hello ji, kaun?", False),
    ("haan ji, main theek hoon", True),
    ("Yes, this is Ramesh, the owner.", True),
    ("जी हाँ, बोलिए", True),
    ("Friends Provisions, boliye", True),                # said the shop name
    ("Saffola Gold 5 liter", False),                     # ordering is not confirming the shop
])
def test_history_needs_shop_confirmation(oms, heard, ok):
    s = start_call("R003", oms)
    s.last_agent_text, s.last_retailer_text = GREETING, heard
    res = call_tool(s, "verify_identity", {"confirmed": True})
    assert res["ok"] is ok and ("context" in res) is ok
    assert ok or res["error"] == "shop_not_confirmed"


@pytest.mark.parametrize("query,status,first", [
    ("safe oil", "did_you_mean", "P006"), ("Safal Awards 1 kg", "did_you_mean", "P010"),
    ("parasoot 500", "did_you_mean", "P001"), ("Masala Oats 20 wala", "exact", "P011"),
])
def test_misheard_brand_gets_did_you_mean(query, status, first):
    r = search(query, "R003")
    assert r.status == status and r.candidates[0].sku_id == first


def test_update_item_on_new_product_gets_add_guards(call):              # replay 9 Dec
    call.last_agent_text, call.last_retailer_text = "दो मिनट बात हो सकती है?", "Haan, boliye"
    assert call_tool(call, "update_item", {"sku_id": "P009", "quantity": 13})["error"] == "not_requested"


def test_declined_product_is_not_added_unless_named(call):
    call.declined.add("P010")
    call.last_agent_text, call.last_retailer_text = "और कुछ?", "haan 9 bhej do"     # not on offer now
    assert call_tool(call, "add_item", {"sku_id": "P010", "quantity": 9})["error"] == "not_requested"
    call.last_retailer_text = "achha Saffola Oats 1 kg 9 bhej do"          # they ask for it themselves
    assert call_tool(call, "add_item", {"sku_id": "P010", "quantity": 9})["ok"]


def test_declined_product_reoffered_and_answered_with_quantity_is_added(call):   # R034, 10 Dec
    call.declined.add("P010")
    call.last_agent_text, call.last_retailer_text = "Saffola Oats 1 kg के 7 भेज दूँ?", "haan 9 bhej do"
    assert call_tool(call, "add_item", {"sku_id": "P010", "quantity": 9})["ok"] and "P010" not in call.declined
    call.declined.add("P006")
    call.last_agent_text, call.last_retailer_text = "Saffola Gold 1 litre के 9 भेज दूँ?", "nahi"
    assert call_tool(call, "add_item", {"sku_id": "P006", "quantity": 9})["error"] == "not_requested"


def test_cross_sell_comes_before_read_back(call):
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    assert call_tool(call, "read_back_order", {})["error"] == "cross_sell_first"
    call_tool(call, "offer_cross_sell", {})
    assert call_tool(call, "read_back_order", {})["ok"]


def test_retailers_number_wins_over_silent_cap(call):                   # replay 9 Dec
    call.last_agent_text = "Saffola Oats 500 g के 15 लिए थे, स्टॉक में 13 हैं, क्या 13 भेज दूँ?"
    call.last_retailer_text = "15 kar do"
    assert call_tool(call, "add_item", {"sku_id": "P009", "quantity": 13})["error"] == "quantity_mismatch"
    res = call_tool(call, "add_item", {"sku_id": "P009", "quantity": 15})
    assert res["error"] == "exceeds_stock" and res["available_units"] == 13


def test_escalation_ticket_keeps_pending_order(call, oms):              # voice test 2
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    res = call_tool(call, "escalate_to_human", {"reason": "wants a person"})
    ticket = oms.tasks(call.call_id)[0]
    assert ticket["pending_order"]["lines"][0]["quantity_units"] == 10
    assert "confirm today's order first" in res["message"]


def test_short_stock_message_offers_send_now_note_rest(call):
    res = call_tool(call, "add_item", {"sku_id": "P006", "quantity": 20})
    assert res["error"] == "exceeds_stock" and "send 13 now" in res["message"] and "7 more" in res["message"]


def test_list_available_products_in_stock_ranked_max_four(call):
    res = call_tool(call, "list_available_products", {})
    names = [i["sku_id"] for i in res["items"]]
    assert len(names) == 4 and res["more_available"] == 15                 # 19 in stock at D001
    assert all(i["usually_buys"] for i in res["items"])                     # R003's own products first
    assert call_tool(call, "list_available_products", {"category": "Livon"})["items"][0]["sku_id"] == "P013"
    assert all(i["sku_id"] != "P012" for i in call_tool(call, "list_available_products",
                                                         {"category": "personal care"})["items"])   # OOS never listed


def test_whatsapp_confirmation_outbox_after_order(call, oms):          # feature 2
    call_tool(call, "add_item", {"sku_id": "P001", "quantity": 10})
    read_back(call)
    call_tool(call, "confirm_order", {})
    [wa] = [t for t in oms.tasks(call.call_id) if t["kind"] == "whatsapp_confirmation"]
    assert wa["sent"] is False and wa["order_id"].startswith("ORD-")
    assert "Parachute Coconut Oil 500 ml × 10 = ₹1,760" in wa["text"] and "EDIT" in wa["text"]


def test_ambiguous_search_with_out_of_stock_pack_logs_possible_lost_demand(call, oms):   # CS03 warning
    res = call_tool(call, "search_products", {"query": "Livon serum"})
    assert res["status"] == "ambiguous"
    [ld] = [i for i in oms.insights(call.call_id) if i["kind"] == "lost_demand"]
    assert ld["sku_id"] == "P012" and ld["confidence"] == "possible"


@pytest.mark.parametrize("outcome", ["CALLBACK", "ESCALATED", "DNC"])
def test_outcome_must_be_backed_by_a_record(call, outcome):            # CS04, 9 Dec run
    res = call_tool(call, "end_call", {"outcome": outcome})
    assert res["error"] == "outcome_not_backed" and call.outcome is None


def test_callback_outcome_ok_once_booked(call):
    call_tool(call, "schedule_callback", {"when": "kal 11 baje"})
    assert call_tool(call, "end_call", {"outcome": "CALLBACK"})["ok"]


def test_cross_sell_only_uses_trial_label_for_trial_packs(oms):
    s = start_call("R069", oms)
    call_tool(s, "verify_identity", {"confirmed": True})
    call_tool(s, "add_item", {"sku_id": "P016", "quantity": 10})
    res = call_tool(s, "offer_cross_sell", {})
    assert res["ok"] and res["suggestion"]["sku_id"] == "P001"
    assert res["suggestion"]["is_trial_pack"] is False
    assert "trial pack" not in res["suggestion"]["reason"].lower()
    assert "Would you like to try 3 packs of Parachute Coconut Oil 500 ml?" in res["message"]
    assert "Do not call it a" in res["message"]


def test_telugu_cross_sell_uses_cross_sell_vs_cross_sell_trial(oms, monkeypatch):
    from app import recommend
    from app.language import telugu_lines
    te = telugu_lines()
    s = start_call("R034", oms)
    s.language = "Telugu"
    call_tool(s, "verify_identity", {"confirmed": True})
    call_tool(s, "add_item", {"sku_id": "P020", "quantity": 7})
    monkeypatch.setattr(recommend, "cross_sell", lambda *a, **k: {
        "sku_id": "P013", "name": "Livon Serum 50 ml", "suggested_qty": 3,
        "unit_price_inr": 96, "reason": "cross-sell", "is_trial_pack": False, "margin_per_pack_inr": 21})
    res = call_tool(s, "offer_cross_sell", {})
    assert te["cross_sell"].format(product="Livon Serum 50 ml", qty=3) in res["message"]
    s2 = start_call("R034", oms)
    s2.language = "Telugu"
    call_tool(s2, "verify_identity", {"confirmed": True})
    call_tool(s2, "add_item", {"sku_id": "P020", "quantity": 7})
    monkeypatch.setattr(recommend, "cross_sell", lambda *a, **k: {
        "sku_id": "P013", "name": "Livon Serum Trial 20 ml", "suggested_qty": 3,
        "unit_price_inr": 50, "reason": "trial", "is_trial_pack": True, "margin_per_pack_inr": 10})
    res2 = call_tool(s2, "offer_cross_sell", {})
    assert te["cross_sell_trial"].format(product="Livon Serum Trial 20 ml", qty=3) in res2["message"]
