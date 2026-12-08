"""Loads the synthetic workbook once and exposes it as plain Python dicts.

Everything else in the app reads data through `get_store()`, so swapping the Excel file
for a real database / distributor API later only changes this module.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from app import config


def parse_pack_size(text: str) -> tuple[float, str]:
    """'500 ml' -> (500, 'ml'); '1 litre' -> (1000, 'ml'); '1 kg' -> (1000, 'g')."""
    m = re.match(r"\s*([\d.]+)\s*([a-zA-Z]+)", str(text))
    if not m:
        raise ValueError(f"Unparseable pack size: {text!r}")
    value, unit = float(m.group(1)), m.group(2).lower()
    if unit in ("l", "litre", "liter", "ltr"):
        return value * 1000, "ml"
    if unit == "kg":
        return value * 1000, "g"
    if unit in ("gm", "gms", "gram", "grams"):
        return value, "g"
    return value, unit


@dataclass
class Store:
    retailers: dict[str, dict] = field(default_factory=dict)      # Retailer_Master + Preferences
    products: dict[str, dict] = field(default_factory=dict)       # SKU_ID -> product row
    history: dict[str, list[dict]] = field(default_factory=dict)  # Retailer_ID -> purchase rows
    inventory: dict[tuple[str, str], dict] = field(default_factory=dict)  # (Distributor, SKU) -> stock
    scenarios: list[dict] = field(default_factory=list)

    # ---- convenience lookups -------------------------------------------------
    def retailer(self, retailer_id: str) -> dict:
        if retailer_id not in self.retailers:
            raise KeyError(f"Unknown retailer {retailer_id}")
        return self.retailers[retailer_id]

    def stock(self, retailer_id: str, sku_id: str) -> dict:
        """Stock at the distributor mapped to this retailer (brief: always use the mapping)."""
        dist = self.retailer(retailer_id)["Distributor_ID"]
        return self.inventory.get((dist, sku_id), {"Available_Stock_Units": 0, "Stock_Status": "Out of stock"})

    def available(self, retailer_id: str, sku_id: str) -> int:
        return int(self.stock(retailer_id, sku_id)["Available_Stock_Units"])

    def history_for(self, retailer_id: str) -> dict[str, dict]:
        return {row["SKU_ID"]: row for row in self.history.get(retailer_id, [])}


def _records(df: pd.DataFrame) -> list[dict]:
    return df.to_dict(orient="records")


def load_store(path=config.DATA_PATH) -> Store:
    sheets = pd.read_excel(path, sheet_name=None)
    s = Store()

    prefs = {r["Retailer_ID"]: r for r in _records(sheets["Retailer_Preferences"])}
    for r in _records(sheets["Retailer_Master"]):
        merged = {**r, **{k: v for k, v in prefs.get(r["Retailer_ID"], {}).items() if k != "Retailer_ID"}}
        merged["Do_Not_Call"] = str(merged.get("Do_Not_Call_Flag", "No")).strip().lower() == "yes"
        s.retailers[r["Retailer_ID"]] = merged

    for p in _records(sheets["Product_Master"]):
        p["size_value"], p["size_unit"] = parse_pack_size(p["Pack_Size"])
        p["display"] = f"{p['Product_Name']} {p['Pack_Size']}"
        s.products[p["SKU_ID"]] = p

    for h in _records(sheets["Purchase_History"]):
        s.history.setdefault(h["Retailer_ID"], []).append(h)

    for i in _records(sheets["Distributor_Inventory"]):
        s.inventory[(i["Distributor_ID"], i["SKU_ID"])] = i

    s.scenarios = _records(sheets["Call_Scenarios"])
    return s


@lru_cache(maxsize=1)
def get_store() -> Store:
    return load_store()


def audit(store: Store) -> list[str]:
    """Data-quality findings we surface in the README / deck (brief tests 'imperfect data')."""
    findings = []
    dnc = [rid for rid, r in store.retailers.items() if r["Do_Not_Call"]]
    findings.append(f"Do-Not-Call retailers: {', '.join(dnc)} (R001 is the brief's example retailer).")
    findings.append(f"Inventory rows: {len(store.inventory)} (README says 100).")
    findings.append(f"Call scenarios: {len(store.scenarios)} (README says 20).")
    oos = sum(1 for v in store.inventory.values() if int(v["Available_Stock_Units"]) == 0)
    findings.append(f"Out-of-stock distributor-SKU pairs: {oos}.")
    findings.append("No box/carton-to-piece conversion is supplied, so the agent must ask, never guess.")
    findings.append("'10 litre Saffola Gold' can mean 10 x 1 L (P006) or 2 x 5 L (P007): agent must ask.")
    findings.append(f"Order_Date + Days_Since_Last_Order = {config.TODAY} for every row: used as 'today'.")
    ratios = [h["Days_Since_Last_Order"] / store.retailers[h["Retailer_ID"]]["Purchase_Frequency_Days"]
              for rows in store.history.values() for h in rows]
    share = sum(r >= config.DUE_THRESHOLD for r in ratios) / len(ratios)
    findings.append(f"Purchase cycles are often shorter than days-since-last-order: {share:.0%} of "
                    f"retailer-SKU rows are past their cycle (median {sorted(ratios)[len(ratios)//2]:.1f}x, "
                    f"max {max(ratios):.1f}x). So recommendations keep only the 3 most overdue products, "
                    "urgency is capped at 2x for ranking, and daily capacity decides who is called today. "
                    "Per-SKU cycles are not estimated: there is no previous-order date.")
    return findings
