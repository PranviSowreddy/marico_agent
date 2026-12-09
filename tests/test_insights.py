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
