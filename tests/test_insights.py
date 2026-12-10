"""Business views: distributor stock-out early warning (and, below, the visit list)."""
from app.data import get_store
from app.insights import stockout_alerts
from app.oms import OMS


def test_stockout_alert_from_data_alone(tmp_path):
    alerts = stockout_alerts(OMS(tmp_path / "o.sqlite3"))
    top = alerts[0]
    assert (top["distributor_id"], top["sku_id"], top["stock_units"]) == ("D005", "P007", 0)
    assert top["severity"] == "high" and top["at_risk_inr"] == top["restock_units"] * 820


def test_lost_demand_from_calls_is_counted(tmp_path):
    oms = OMS(tmp_path / "o.sqlite3")
    oms.add_insight("C1", "R003", "lost_demand", {"sku_id": "P012", "reason": "out_of_stock", "requested_units": 5})
    oms.add_insight("C2", "R003", "lost_demand", {"sku_id": "P006", "reason": "exceeds_stock",
                                                  "requested_units": 30, "available": 13})
    by = {(a["distributor_id"], a["sku_id"]): a for a in stockout_alerts(oms, limit=500)}
    assert by[("D001", "P012")]["asked_units"] == 5 and by[("D001", "P012")]["est_lost_inr"] == 5 * 144
    assert by[("D001", "P006")]["asked_units"] == 17          # only the shortfall, not the 13 supplied
    assert "asked for it on calls" in by[("D001", "P012")]["headline"]


def test_visit_list_reasons_and_dnc_respected(tmp_path):
    from app.insights import visit_list
    oms = OMS(tmp_path / "o.sqlite3")
    oms.add_task("C1", "R003", "complaint", {"description": "3 packets short"})
    oms.add_task("C2", "R012", "escalation", {"reason": "wants a person", "pending_order": {"total_value_inr": 2640}})
    oms.add_insight("C3", "R005", "lost_demand", {"sku_id": "P012", "reason": "out_of_stock"})
    oms.add_insight("C4", "R005", "lost_demand", {"sku_id": "P007", "reason": "out_of_stock"})
    oms.add_task("C5", "R009", "complaint", {"description": "late"})
    oms.add_task("C6", "R009", "do_not_call", {"reason": "annoyed"})
    v = {x["retailer_id"]: x for x in visit_list(oms)}
    assert v["R003"]["priority"] == "high" and "3 packets short" in v["R003"]["reasons"][0]
    assert "₹2,640" in v["R012"]["reasons"][0]
    assert v["R005"]["priority"] == "medium" and "2 products" in v["R005"]["reasons"][0]
    assert "R009" not in v                                          # asked not to be called: left out
    assert list(v)[:2] == ["R012", "R003"] or v["R012"]["priority"] == "high"


def test_kpis_cost_per_order_ai_vs_human(tmp_path):                  # step 1a
    from app import config
    from app.insights import kpis
    oms = OMS(tmp_path / "o.sqlite3")
    ev = [{"kind": "llm", "provider": "haiku", "model": "anthropic/claude-haiku-5.5",
           "prompt_tokens": 100_000, "completion_tokens": 2_000},
          {"kind": "stt_audio", "seconds": 60}, {"kind": "tts_chars", "chars": 1000}]
    oms.save_call("C1", "R003", {"outcome": "ORDER_PLACED", "events": ev, "duration_s": 120})
    oms.save_call("C2", "R005", {"outcome": "NO_ORDER", "events": [], "duration_s": 60})
    oms.save_order({"order_id": "O1", "call_id": "C1", "retailer_id": "R003", "total_value_inr": 1760, "lines": [], "confirmed_at": "2026-11-20T10:00:00"})
    k = kpis(oms)
    # LLM: (100k x 0.10 + 2k x 0.50)/1e6 USD = 0.011 USD = Rs 0.935; STT 1 min = Rs 0.5; TTS 1k chars = TTS_INR_PER_1K_CHARS
    assert k["calls"] == 2 and k["orders"] == 1 and k["conversion"] == 0.5 and k["avg_call_seconds"] == 90
    assert k["ai_cost_per_call_inr"] == round((0.935 + 0.5 + config.TTS_INR_PER_1K_CHARS) / 2, 2)
    assert k["human_cost_per_order_inr"] == 30.0                       # Rs 15 per call / 50% conversion


def test_reset_clears_everything(tmp_path):                            # step 2
    oms = OMS(tmp_path / "o.sqlite3")
    oms.add_task("C1", "R003", "complaint", {"description": "x"})
    oms.save_call("C1", "R003", {"outcome": "NO_ORDER", "events": []})
    assert oms.reset() == {"orders": 0, "tasks": 1, "insights": 0, "calls": 1}
    assert oms.tasks() == [] and oms.calls() == []
