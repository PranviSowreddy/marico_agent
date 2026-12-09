"""Order state machine + validation. The single source of truth for what gets ordered.

Rules enforced here (not in the prompt):
  - quantity must be a positive whole number of sellable units
  - boxes/cartons are never converted (no conversion in the data) -> ask the retailer
  - never above the distributor's available stock; out-of-stock SKUs rejected
  - confirm() only right after a read-back, and only if nothing changed since
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from app.catalog import alternatives
from app.data import Store, get_store

PIECE_UNITS = {"piece", "pieces", "pc", "pcs", "unit", "units", "pack", "packs", "packet", "packets",
               "bottle", "bottles", "sachet", "sachets", "jar", "jars", "nag", "", None}
DOZEN_UNITS = {"dozen", "dozens", "darjan", "darzan"}
BOX_UNITS = {"box", "boxes", "carton", "cartons", "case", "cases", "peti", "dabba", "crate", "outer"}
LITRE_UNITS = {"litre", "litres", "liter", "liters", "l", "ltr"}


class OrderError(Exception):
    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details

    def as_dict(self) -> dict:
        return {"ok": False, "error": self.code, "message": self.message, **self.details}


@dataclass
class Order:
    retailer_id: str
    store: Store = field(default_factory=get_store, repr=False)
    lines: dict[str, int] = field(default_factory=dict)        # sku_id -> units
    state: str = "TAKING_ORDER"                                 # TAKING_ORDER | READ_BACK | CONFIRMED
    _readback_hash: str | None = None
    lost_demand: list[dict] = field(default_factory=list)       # OOS / over-stock requests

    # ---- helpers ---------------------------------------------------------------
    def _hash(self) -> str:
        return hashlib.sha1(json.dumps(sorted(self.lines.items())).encode()).hexdigest()

    def _product(self, sku_id: str) -> dict:
        if sku_id not in self.store.products:
            raise OrderError("unknown_sku", f"{sku_id} is not a valid SKU. Use search_products first.")
        return self.store.products[sku_id]

    def to_units(self, sku_id: str, quantity, unit: str | None) -> int:
        p = self._product(sku_id)
        u = (unit or "").strip().lower()
        try:
            q = float(quantity)
        except (TypeError, ValueError):
            raise OrderError("bad_quantity", "Quantity must be a number. Ask the retailer for an exact quantity.")
        if q <= 0 or q != int(q):
            raise OrderError("bad_quantity", "Quantity must be a positive whole number. Ask for an exact quantity.")
        q = int(q)
        if u in BOX_UNITS:
            raise OrderError("ask_conversion",
                             f"No box/carton size is defined for {p['display']}. Do not guess: ask the retailer "
                             f"how many pieces they want.", requested=f"{q} {u}")
        if u in DOZEN_UNITS:
            return q * 12
        if u in LITRE_UNITS:
            if p["size_unit"] != "ml":
                raise OrderError("bad_unit", f"{p['display']} is not sold by volume. Ask how many packs.")
            pack_l = p["size_value"] / 1000
            units = q / pack_l
            if units != int(units):
                raise OrderError("bad_unit", f"{q} litres is not a whole number of {p['Pack_Size']} packs. "
                                             f"Ask the retailer how many packs.")
            return int(units)
        if u in PIECE_UNITS:
            return q
        raise OrderError("bad_unit", f"Unit '{unit}' is not understood. Ask how many pieces/packs.")

    def _check_stock(self, sku_id: str, units: int) -> None:
        p = self._product(sku_id)
        avail = self.store.available(self.retailer_id, sku_id)
        if avail <= 0:
            self.lost_demand.append({"sku_id": sku_id, "requested_units": units, "reason": "out_of_stock"})
            raise OrderError("out_of_stock", f"{p['display']} is out of stock at the distributor. Tell the retailer "
                                             f"and offer an alternative only if relevant, without pressure.",
                             alternatives=alternatives(self.retailer_id, sku_id, self.store))
        if units > avail:
            self.lost_demand.append({"sku_id": sku_id, "requested_units": units, "available": avail,
                                     "reason": "exceeds_stock"})
            raise OrderError("exceeds_stock", f"Only {avail} units of {p['display']} are available. Tell the "
                                              f"retailer and ask whether to take {avail}. If they insist on {units}, "
                                              f"say: you will send {avail} now and note that they need "
                                              f"{units - avail} more (already logged as lost demand).",
                             available_units=avail)

    def _changed(self) -> None:
        if self.state == "CONFIRMED":
            raise OrderError("already_confirmed", "Order is already confirmed and cannot be changed.")
        self.state = "TAKING_ORDER"
        self._readback_hash = None

    # ---- operations ------------------------------------------------------------
    def add_item(self, sku_id: str, quantity, unit: str | None = "piece") -> dict:
        units = self.to_units(sku_id, quantity, unit)
        new_total = self.lines.get(sku_id, 0) + units
        self._check_stock(sku_id, new_total)
        self._changed()
        self.lines[sku_id] = new_total
        return {"ok": True, "sku_id": sku_id, "quantity_units": new_total,
                "message": f"{self.store.products[sku_id]['display']}: {new_total} units in order."}

    def update_item(self, sku_id: str, quantity, unit: str | None = "piece") -> dict:
        units = self.to_units(sku_id, quantity, unit)
        self._check_stock(sku_id, units)
        self._changed()
        self.lines[sku_id] = units
        return {"ok": True, "sku_id": sku_id, "quantity_units": units,
                "message": f"{self.store.products[sku_id]['display']} updated to {units} units."}

    def remove_item(self, sku_id: str) -> dict:
        if sku_id not in self.lines:
            raise OrderError("not_in_order", f"{sku_id} is not in the order.")
        self._changed()
        del self.lines[sku_id]
        return {"ok": True, "message": "Removed."}

    def summary(self) -> dict:
        lines, total = [], 0
        for sku, units in self.lines.items():
            p = self.store.products[sku]
            price = int(p["Distributor_Billing_Price_INR"])
            lines.append({"sku_id": sku, "product": p["Product_Name"], "pack_size": p["Pack_Size"],
                          "quantity_units": units, "unit_price_inr": price, "line_value_inr": units * price})
            total += units * price
        return {"lines": lines, "total_value_inr": total, "state": self.state}

    def read_back(self) -> dict:
        if not self.lines:
            raise OrderError("empty_order", "The order is empty. Nothing to read back.")
        if self.state == "CONFIRMED":
            raise OrderError("already_confirmed", "Order is already confirmed.")
        self.state = "READ_BACK"
        self._readback_hash = self._hash()
        return {"ok": True, **self.summary(),
                "message": "Read every line and the total to the retailer, then ask for explicit confirmation."}

    def confirm(self) -> dict:
        if self.state == "CONFIRMED":
            raise OrderError("already_confirmed", "The order is already confirmed. Thank the retailer and end the call.")
        if self.state != "READ_BACK" or self._readback_hash != self._hash():
            raise OrderError("needs_read_back", "Read back the full current order before confirming.")
        self.state = "CONFIRMED"
        return {"ok": True, **self.summary()}
