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
