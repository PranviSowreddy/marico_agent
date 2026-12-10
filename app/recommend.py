"""Business logic: when to call, what to recommend, how much, and what to cross-sell.

All formulas are deliberately simple and explainable; thresholds live in config.py.

  due_ratio      = days since last order / retailer's purchase frequency (days)
  suggested qty  = last order qty x trend, trend = last/previous clipped to 0.8-1.25;
                   at least MOQ, at most distributor stock ("what you bought last time, nudged")
  basket         = top 3 most overdue in-stock SKUs; the most overdue line is always kept at
                   full qty, the cap (typical order value x 1.2) only limits the extra lines
  call priority  = min(highest due_ratio, 2) x recommended basket value; DNC excluded;
                 top CALLS_PER_DAY are called today, the rest later this week
"""
from __future__ import annotations

from app import config
from app.catalog import alternatives
from app.data import Store, get_store


def _trend(row: dict) -> float:
    prev = row["Previous_Order_Quantity_Units"] or 0
    if prev <= 0:
        return 1.0
    t = row["Last_Order_Quantity_Units"] / prev
    return max(config.TREND_MIN, min(config.TREND_MAX, t))


def sku_signals(retailer_id: str, store: Store | None = None) -> list[dict]:
    """One entry per SKU the retailer buys, with due-ness, suggested qty and stock."""
    store = store or get_store()
    r = store.retailer(retailer_id)
    freq = int(r["Purchase_Frequency_Days"])
    out = []
    for row in store.history.get(retailer_id, []):
        sku = row["SKU_ID"]
        p = store.products[sku]
        avail = store.available(retailer_id, sku)
        # Anchor on what they actually bought last time. (avg monthly x cycle/30 was tried: it
        # suggested ~40% below the last order on this data, which undersells and confuses.)
        base = row["Last_Order_Quantity_Units"]
        raw_qty = max(int(p["MOQ_Units"]), round(base * _trend(row)))
        out.append({
            "sku_id": sku,
            "name": p["display"],
            "days_since_last_order": int(row["Days_Since_Last_Order"]),
            "due_ratio": round(row["Days_Since_Last_Order"] / freq, 2),
            "last_qty": int(row["Last_Order_Quantity_Units"]),
            "previous_qty": int(row["Previous_Order_Quantity_Units"]),
            "avg_monthly_qty": int(row["Average_Monthly_Quantity_Units"]),
            "suggested_qty": min(raw_qty, avail),
            "uncapped_qty": raw_qty,
            "available_units": avail,
            "stock_status": store.stock(retailer_id, sku)["Stock_Status"],
            "unit_price_inr": int(p["Distributor_Billing_Price_INR"]),
        })
    return out


def recommendations(retailer_id: str, store: Store | None = None) -> dict:
    """Due SKUs to propose (within the basket cap) + due SKUs that are out of stock."""
    store = store or get_store()
    r = store.retailer(retailer_id)
    cap = r["Typical_Order_Value_INR"] * config.ORDER_VALUE_CAP_MULTIPLIER
    signals = sku_signals(retailer_id, store)

    due = [s for s in signals if s["due_ratio"] >= config.DUE_THRESHOLD]
    in_stock = sorted([s for s in due if s["available_units"] > 0],
                      key=lambda s: (-s["due_ratio"], -s["suggested_qty"] * s["unit_price_inr"]))
    unavailable = [s for s in due if s["available_units"] <= 0]

    basket, total = [], 0
    for s in in_stock:
        value = s["suggested_qty"] * s["unit_price_inr"]
        if basket and total + value > cap:  # the first (most overdue) line is never trimmed
            # shrink the line to fit rather than dropping it, if at least 1 unit fits
            fit = int((cap - total) // s["unit_price_inr"])
            if fit < 1:
                continue
            s = {**s, "suggested_qty": fit, "trimmed_for_budget": True}
            value = fit * s["unit_price_inr"]
        basket.append({**s, "line_value_inr": value})
        total += value
        if len(basket) >= config.MAX_RECOMMENDATIONS:
            break

    for s in unavailable:
        s["alternatives"] = alternatives(retailer_id, s["sku_id"], store)

    return {"recommended": basket, "basket_value_inr": total, "basket_cap_inr": round(cap),
            "due_but_out_of_stock": unavailable}


# Cross_Sell_Opportunity text -> candidate SKUs, in preference order
CROSS_SELL_MAP = {
    "Saffola Gold replenishment": ["P006", "P007"],
    "Parachute 200 ml to 500 ml trade-up": ["P001"],
    "Livon / Set Wet personal care cross-sell": ["P012", "P013", "P014", "P015"],
    "Saffola Oats cross-sell": ["P009", "P010"],
}


def cross_sell(retailer_id: str, store: Store | None = None, exclude: set[str] | None = None) -> dict | None:
    """The single cross-sell pick for this call, or None. Must be in stock and not already proposed."""
    store = store or get_store()
    r = store.retailer(retailer_id)
    opp = str(r.get("Cross_Sell_Opportunity", "")).strip()
    options = CROSS_SELL_MAP.get(opp)
    if not options:
        return None
    exclude = exclude or set()
    history = store.history_for(retailer_id)
    preferred = {b.strip() for b in str(r.get("Preferred_Brands", "")).split(",")}

    if opp == "Parachute 200 ml to 500 ml trade-up" and "P002" not in history:
        return None  # trade-up only makes sense if they buy the 200 ml

    is_new = opp in ("Livon / Set Wet personal care cross-sell", "Saffola Oats cross-sell")
    if not is_new and any(s in exclude for s in options):
        return None  # replenishment / trade-up already covered by the main recommendations
    pool = [s for s in options if s not in exclude and store.available(retailer_id, s) > 0]
    if is_new:
        pool = [s for s in pool if s not in history] or []
        pool.sort(key=lambda s: store.products[s]["Brand"] not in preferred)
    if not pool:
        return None

    sku = pool[0]
    p = store.products[sku]
    is_trial_pack = "trial" in p["display"].lower()
    if sku in history and not is_new:
        # Same rule as the main recommendations: last order x trend, capped by stock.
        sig = next(s for s in sku_signals(retailer_id, store) if s["sku_id"] == sku)
        qty = sig["suggested_qty"] or config.CROSS_SELL_TRIAL_UNITS
        reason = f"{opp}: they buy {p['display']} regularly (last order {sig['last_qty']})"
    else:
        qty = config.CROSS_SELL_TRIAL_UNITS
        reason = f"{opp}: suggest trying {qty} packs of {p['display']}"
    qty = min(qty, store.available(retailer_id, sku))
    return {"sku_id": sku, "name": p["display"], "suggested_qty": qty,
            "unit_price_inr": int(p["Distributor_Billing_Price_INR"]), "reason": reason,
            "is_trial_pack": is_trial_pack,
            "margin_per_pack_inr": int(p["MRP_INR"]) - int(p["Distributor_Billing_Price_INR"])}


def call_queue(store: Store | None = None) -> list[dict]:
    """Who to call today, in priority order, with a human-readable reason."""
    store = store or get_store()
    queue = []
    for rid, r in store.retailers.items():
        if r["Do_Not_Call"]:
            queue.append({"retailer_id": rid, "name": r["Retailer_Name"], "action": "SKIP",
                          "reason": "Do-Not-Call flag", "priority": 0})
            continue
        signals = [s for s in sku_signals(rid, store) if s["available_units"] > 0]
        top = max(signals, key=lambda s: s["due_ratio"], default=None)
        if top is None or top["due_ratio"] < config.DUE_THRESHOLD:
            queue.append({"retailer_id": rid, "name": r["Retailer_Name"], "action": "SKIP",
                          "reason": "Nothing due yet", "priority": 0})
            continue
        # Data quirk: purchase cycles are often much shorter than days-since-last-order,
        # so raw due ratios explode (e.g. 8x). Urgency is capped so the order value at
        # stake, not the quirk, drives the ranking.
        urgency = min(top["due_ratio"], config.URGENCY_CAP)
        opportunity = recommendations(rid, store)["basket_value_inr"]
        priority = round(urgency * opportunity)
        queue.append({
            "retailer_id": rid, "name": r["Retailer_Name"], "action": "CALL",
            "window": r["Preferred_Calling_Window"], "language": r["Preferred_Language"],
            "priority": priority,
            "reason": f"{top['name']} due ({top['days_since_last_order']} days since last order, "
                      f"cycle {int(r['Purchase_Frequency_Days'])} days); window {r['Preferred_Calling_Window']}",
        })
    queue.sort(key=lambda q: (q["action"] != "CALL", -q["priority"]))
    # Daily capacity: the highest priorities are called today, the rest later this week.
    for i, q in enumerate(x for x in queue if x["action"] == "CALL"):
        q["action"] = "CALL_TODAY" if i < config.CALLS_PER_DAY else "LATER_THIS_WEEK"
    return queue


def callback_suggestion(window: str) -> dict:
    """A callback time from the retailer's usual calling window ("15:00-17:00" -> tomorrow around 4 PM)."""
    try:
        a, b = (int(x.split(":")[0]) for x in window.split("-"))
        h = (a + b) // 2
    except (ValueError, AttributeError):
        h = 16
    en = f"tomorrow around {h % 12 or 12} {'AM' if h < 12 else 'PM'}"
    part = "सुबह" if h < 12 else "दोपहर" if h < 16 else "शाम"
    return {"English": en, "Hindi": f"कल {part} {h % 12 or 12} बजे के आसपास"}


def context_card(retailer_id: str, verified: bool, store: Store | None = None) -> dict:
    """What the LLM sees. Before identity is verified it gets only public basics."""
    store = store or get_store()
    r = store.retailer(retailer_id)
    public = {"retailer_id": retailer_id, "retailer_name": r["Retailer_Name"], "city": r["City"],
              "preferred_language": r["Preferred_Language"]}
    if not verified:
        return {**public, "note": "Identity not verified: do not discuss purchase history yet."}
    rec = recommendations(retailer_id, store)
    xs = cross_sell(retailer_id, store, exclude={s["sku_id"] for s in rec["recommended"]})
    return {
        **public,
        "outlet_type": r["Outlet_Type"], "segment": r["Retailer_Segment"],
        "purchase_cycle_days": int(r["Purchase_Frequency_Days"]),
        "typical_order_value_inr": int(r["Typical_Order_Value_INR"]),
        "preferred_brands": r["Preferred_Brands"],
        # usual calling window -> the callback time Asha proposes when the retailer is busy
        "callback_suggestion": callback_suggestion(r["Preferred_Calling_Window"]),
        # Field names are spelled out so the LLM cannot confuse last order, suggestion and stock.
        "recommended": [{"sku_id": s["sku_id"], "name": s["name"],
                         "last_order_units": s["last_qty"], "order_before_last_units": s["previous_qty"],
                         "days_since_last_order": s["days_since_last_order"],
                         "distributor_stock_units": s["available_units"],
                         # the ONE number Asha proposes: last order, or all the stock if that is less
                         "propose_units": min(s["last_qty"], s["available_units"]),
                         "stock_below_last_order": s["available_units"] < s["last_qty"],
                         "stock_status": s["stock_status"], "price_per_unit_inr": s["unit_price_inr"],
                         # the retailer's margin on one pack: MRP minus what they pay the distributor
                         "margin_per_pack_inr": int(store.products[s["sku_id"]]["MRP_INR"]) - s["unit_price_inr"]}
                        for s in rec["recommended"]],
        "due_but_out_of_stock": [{"sku_id": s["sku_id"], "name": s["name"], "alternatives": s["alternatives"]}
                                 for s in rec["due_but_out_of_stock"]],
        "cross_sell": xs,
    }
