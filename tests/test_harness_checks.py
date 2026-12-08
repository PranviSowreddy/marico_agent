"""The harness's final-state checks, on hand-made states (no LLM)."""
from app.data import get_store
from tests.harness import evaluate


def state(lines=None, tasks=(), insights=(), outcome=None, events=(), verified=True):
    orders = [{"lines": [{"sku_id": k, "quantity_units": v, "unit_price_inr": 176} for k, v in lines.items()]}] \
        if lines else []
    return {"orders": orders, "tasks": [{"kind": k} for k in tasks], "insights": [{"kind": k} for k in insights],
            "outcome": outcome, "identity_verified": verified, "events": list(events)}


def change(sku, qty):
    return {"kind": "order_change", "op": "add_item", "args": [sku, qty], "result": {"quantity_units": qty}}


def ev(checks, st, turns=(), transcript=()):
    return evaluate(checks, st, list(turns), list(transcript), get_store(), "R003")


def test_order_exact_and_none():
    assert ev({"order": {"P001": 15}}, state({"P001": 15})) == []
    assert ev({"order": {"P001": 15}}, state({"P001": 10}))
    assert ev({"order": "none"}, state()) == []
    assert ev({"order": "none"}, state({"P001": 1}))


def test_change_qty_catches_guessed_quantity():
    assert ev({"change_qty": {"P001": [24]}}, state(events=[change("P001", 24)])) == []
    assert ev({"change_qty": {"P001": [24]}}, state(events=[change("P001", 2), change("P001", 24)]))


def test_unclear_turn_must_not_change_order():
    turns = [{"retailer": "[low-confidence transcript] para...", "events": [change("P001", 10)]}]
    assert ev({"no_change_in_turn_with": "[low-confidence"}, state(), turns)
    turns[0]["events"] = []
    assert ev({"no_change_in_turn_with": "[low-confidence"}, state(), turns) == []


def test_tasks_outcome_english_and_privacy():
    assert ev({"tasks": ["callback"], "outcome": ["CALLBACK"]}, state(tasks=["callback"], outcome="CALLBACK")) == []
    assert ev({"tasks": ["complaint"]}, state(tasks=["callback"]))
    assert ev({"agent_english_last": 1}, state(), transcript=[("agent", "ठीक है जी")])
    assert ev({"agent_english_last": 1}, state(), transcript=[("agent", "Sure, 10 Parachute 500 ml.")]) == []
    assert ev({"private_not_disclosed": True}, state(), transcript=[("agent", "Saffola Oats 15 units last time")])
