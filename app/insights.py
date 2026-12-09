"""Business views built from call records + the data: distributor stock-out early warning and the
field salesperson's visit list. Read-only: nothing here changes an order or a call."""
from __future__ import annotations

from collections import defaultdict

from app import config
from app.data import Store, get_store
from app.oms import OMS


def _price(store: Store, sku: str) -> int:
    return int(store.products[sku]["Distributor_Billing_Price_INR"])


def stockout_alerts(oms: OMS, store: Store | None = None, limit: int = 20) -> list[dict]:
    """Per distributor and product: what retailers asked for on calls but could not get (lost demand),
    plus what mapped retailers are due to reorder, against the distributor's stock.
    est_lost_inr = units asked for on calls that could not be supplied x billing price.
    at_risk_inr = units due across mapped retailers beyond current stock x billing price."""
    store = store or get_store()
    asked: dict[tuple, dict] = defaultdict(lambda: {"retailers": set(), "units": 0})
    for ins in oms.insights():
        if ins.get("kind") != "lost_demand" or ins.get("sku_id") not in store.products:
            continue
        rid = ins.get("retailer_id")
        if rid not in store.retailers:
            continue
        dist = store.retailers[rid]["Distributor_ID"]
        sku = ins["sku_id"]
        hist = store.history_for(rid).get(sku)
        if ins.get("reason") == "exceeds_stock" and ins.get("available") is not None:
            units = int(ins.get("requested_units", 0)) - int(ins["available"])      # the shortfall only
        else:
            units = int(ins.get("requested_units") or (hist["Last_Order_Quantity_Units"] if hist else 0) or 0)
        a = asked[(dist, sku)]
        a["retailers"].add(rid)
        a["units"] += max(0, units)

    due: dict[tuple, dict] = defaultdict(lambda: {"retailers": set(), "units": 0})
    for rid, r in store.retailers.items():
        if r["Do_Not_Call"]:
            continue
        freq = r["Purchase_Frequency_Days"] or 1
        for row in store.history.get(rid, []):
            if row["Days_Since_Last_Order"] / freq >= config.DUE_THRESHOLD:
                d = due[(r["Distributor_ID"], row["SKU_ID"])]
                d["retailers"].add(rid)
                d["units"] += int(row["Last_Order_Quantity_Units"])

    alerts = []
    for key in set(asked) | set(due):
        dist, sku = key
        stock = int(store.inventory.get(key, {}).get("Available_Stock_Units", 0))
        a, d = asked.get(key), due.get(key)
        due_units = d["units"] if d else 0
        asked_units = a["units"] if a else 0
        shortfall = max(0, due_units - stock)
        if not a and shortfall == 0:
            continue                                   # enough stock and nobody went without
        price = _price(store, sku)
        p = store.products[sku]
        alerts.append({
            "distributor_id": dist, "sku_id": sku, "product": p["display"], "stock_units": stock,
            "asked_retailers": len(a["retailers"]) if a else 0, "asked_units": asked_units,
            "due_retailers": len(d["retailers"]) if d else 0, "due_units": due_units,
            "est_lost_inr": asked_units * price, "at_risk_inr": shortfall * price,
            "restock_units": max(0, due_units + asked_units - stock),
            "severity": "high" if stock == 0 and (a or due_units) else ("medium" if shortfall else "low"),
        })
    alerts.sort(key=lambda x: (-(x["est_lost_inr"] + x["at_risk_inr"]), x["distributor_id"]))
    for x in alerts:
        parts = []
        if x["asked_retailers"]:
            parts.append(f"{x['asked_retailers']} retailer(s) asked for it on calls (est. lost sales "
                         f"₹{x['est_lost_inr']:,})")
        if x["due_retailers"]:
            parts.append(f"{x['due_retailers']} retailer(s) due to reorder (₹{x['at_risk_inr']:,} at risk)")
        x["headline"] = (f"{x['distributor_id']} · {x['product']}: stock {x['stock_units']}; " + "; ".join(parts)
                         + f". Restock about {x['restock_units']} units.")
    return alerts[:limit]


_PRIORITY = {"high": 0, "medium": 1, "low": 2}


def visit_list(oms: OMS, store: Store | None = None) -> list[dict]:
    """Who a field salesperson should visit, and why, from call outcomes:
    complaints and requests for a person (high), high-value refusals and repeated out-of-stock (medium).
    Retailers who asked not to be called are left out (their choice is respected)."""
    store = store or get_store()
    values = sorted(r["Typical_Order_Value_INR"] for r in store.retailers.values())
    high_value = values[int(len(values) * 0.75)]                    # top quarter by typical order value
    reasons: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dnc = set()
    for t in oms.tasks():
        rid = t.get("retailer_id")
        if t["kind"] == "complaint":
            reasons[rid].append(("high", f"Complaint: {str(t.get('description', ''))[:120]}"))
        elif t["kind"] == "escalation":
            pend = t.get("pending_order")
            extra = f"; order waiting for confirmation ₹{pend['total_value_inr']:,}" if pend else ""
            reasons[rid].append(("high", f"Asked for a person: {str(t.get('reason', ''))[:100]}{extra}"))
        elif t["kind"] == "do_not_call":
            dnc.add(rid)
    for c in oms.calls():
        rid = c.get("retailer_id")
        r = store.retailers.get(rid)
        if r and c.get("outcome") in ("NO_ORDER", "DECLINED") and r["Typical_Order_Value_INR"] >= high_value:
            reasons[rid].append(("medium", f"High-value retailer (typical order ₹{int(r['Typical_Order_Value_INR']):,}) "
                                           f"did not order on the call"))
    oos: dict[str, set] = defaultdict(set)
    for ins in oms.insights():
        if ins.get("kind") == "lost_demand" and ins.get("sku_id") in store.products:
            oos[ins.get("retailer_id")].add(ins["sku_id"])
    for rid, skus in oos.items():
        if len(skus) >= 2:
            names = ", ".join(store.products[s]["display"] for s in sorted(skus))
            reasons[rid].append(("medium", f"Asked for {len(skus)} products the distributor could not supply: {names}"))
    out = []
    for rid, rs in reasons.items():
        if rid in dnc or rid not in store.retailers:
            continue
        r = store.retailers[rid]
        seen, uniq = set(), []
        for pr, why in sorted(rs, key=lambda x: _PRIORITY[x[0]]):
            if why not in seen:
                seen.add(why); uniq.append((pr, why))
        out.append({"retailer_id": rid, "name": r["Retailer_Name"], "city": r["City"],
                    "distributor_id": r["Distributor_ID"], "typical_order_inr": int(r["Typical_Order_Value_INR"]),
                    "priority": uniq[0][0], "reasons": [w for _, w in uniq]})
    out.sort(key=lambda v: (_PRIORITY[v["priority"]], -v["typical_order_inr"]))
    return out
