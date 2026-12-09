"""Mock Order Management System. Stores structured records a distributor DMS/OMS would receive.

A real integration would POST the same order JSON to the distributor's API.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders   (order_id TEXT PRIMARY KEY, call_id TEXT, retailer_id TEXT,
                                     created_at TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS tasks    (id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT, retailer_id TEXT,
                                     kind TEXT, created_at TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS insights (id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT, retailer_id TEXT,
                                     kind TEXT, created_at TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS calls    (call_id TEXT PRIMARY KEY, retailer_id TEXT, created_at TEXT, payload TEXT);
"""


class OMS:
    def __init__(self, path=config.OMS_DB_PATH):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)

    @staticmethod
    def now() -> str:
        # Simulation date from the data, current wall-clock time.
        return datetime.combine(config.TODAY, datetime.now().time()).isoformat(timespec="seconds")

    def next_order_id(self) -> str:
        n = self.db.execute("SELECT COUNT(*) FROM orders").fetchone()[0] + 1
        return f"ORD-{config.TODAY:%Y%m%d}-{n:04d}"

    def save_order(self, record: dict) -> dict:
        self.db.execute("INSERT INTO orders VALUES (?,?,?,?,?)",
                        (record["order_id"], record["call_id"], record["retailer_id"],
                         record["confirmed_at"], json.dumps(record)))
        self.db.commit()
        return record

    def add_task(self, call_id: str, retailer_id: str, kind: str, payload: dict) -> dict:
        self.db.execute("INSERT INTO tasks (call_id, retailer_id, kind, created_at, payload) VALUES (?,?,?,?,?)",
                        (call_id, retailer_id, kind, self.now(), json.dumps(payload)))
        self.db.commit()
        return {"kind": kind, **payload}

    def add_insight(self, call_id: str, retailer_id: str, kind: str, payload: dict) -> dict:
        self.db.execute("INSERT INTO insights (call_id, retailer_id, kind, created_at, payload) VALUES (?,?,?,?,?)",
                        (call_id, retailer_id, kind, self.now(), json.dumps(payload)))
        self.db.commit()
        return {"kind": kind, **payload}

    def save_call(self, call_id: str, retailer_id: str, payload: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?)",
                        (call_id, retailer_id, self.now(), json.dumps(payload)))
        self.db.commit()

    # -- reads (used by API / tests) ----------------------------------------------
    def _rows(self, table: str, where: str = "", args=()):
        return [json.loads(r[0]) for r in self.db.execute(f"SELECT payload FROM {table} {where}", args)]

    def orders(self, call_id: str | None = None) -> list[dict]:
        return self._rows("orders", "WHERE call_id=?", (call_id,)) if call_id else self._rows("orders")

    def tasks(self, call_id: str | None = None) -> list[dict]:
        sql = "SELECT call_id, retailer_id, created_at, kind, payload FROM tasks" + (" WHERE call_id=?" if call_id else "")
        return [{"kind": k, "call_id": c, "retailer_id": r, "created_at": ts, **json.loads(p)}
                for c, r, ts, k, p in self.db.execute(sql, (call_id,) if call_id else ())]

    def insights(self, call_id: str | None = None) -> list[dict]:
        sql = "SELECT call_id, retailer_id, created_at, kind, payload FROM insights" + (" WHERE call_id=?" if call_id else "")
        return [{"kind": k, "call_id": c, "retailer_id": r, "created_at": ts, **json.loads(p)}
                for c, r, ts, k, p in self.db.execute(sql, (call_id,) if call_id else ())]

    def calls(self) -> list[dict]:
        """Every saved call record (outcome, events, language...) with its id and retailer."""
        return [{"call_id": c, "retailer_id": r, "created_at": ts, **json.loads(p)}
                for c, r, ts, p in self.db.execute("SELECT call_id, retailer_id, created_at, payload FROM calls")]

    def reset(self) -> dict:
        """Clear orders, tasks, insights and call logs so a demo starts clean. Returns what was removed."""
        counts = {t: self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("orders", "tasks", "insights", "calls")}
        for t in counts:
            self.db.execute(f"DELETE FROM {t}")
        self.db.commit()
        return counts
