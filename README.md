# Marico AI Telecalling Agent (prototype)

An AI sales agent that calls a General Trade retailer, recommends products from their purchase
history, checks distributor stock, captures and validates an order, reads it back, gets explicit
confirmation and writes a structured order record.

**Design principle: the LLM talks; code owns the truth.** Prices, stock, units and order state are
enforced in Python, so the agent cannot oversell, guess units, confirm without a read-back,
promise discounts, or reveal purchase history before confirming who it is talking to.

## Status
- **M1 (done):** data layer, SKU search, recommendations, order state machine, tools, mock OMS,
  call queue, 38 unit tests.
- M2: text-mode agent (LLM). M3: scenario harness. M4: voice web app. M5: polish. M6: deck.

## Setup (Mac)
```bash
brew install python@3.12
cd marico-agent
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your keys into .env
python -m pytest -q         # expect: 38 passed
python -m scripts.plan_calls
```

## Code map
| File | What it does |
|---|---|
| `app/config.py` | All business thresholds (due threshold, basket cap, trend band, "today") |
| `app/data.py` | Loads the workbook; retailer → distributor → stock lookups; data audit |
| `app/catalog.py` | SKU search: synonyms, Devanagari, STT typos, sizes, "20 wala" prices, total volume, history ranking |
| `app/recommend.py` | Due-ness, suggested quantities, basket cap, cross-sell, call queue, context card |
| `app/order.py` | Order state machine and validation (stock, units, read-back before confirm) |
| `app/tools.py` | Tools the LLM can call + call session; no discount tool by design |
| `app/oms.py` | SQLite mock OMS: orders, callbacks, complaints, escalations, DNC, insights |
| `tests/test_tools.py` | Unit tests mapped to the call scenarios (CS01-CS19) |
| `scripts/plan_calls.py` | Today's prioritised call list with reasons → `call_queue.csv` |

## Business logic (summary)
- **When to call:** skip Do-Not-Call; priority = urgency (days since last order ÷ purchase cycle,
  capped at 2) × value of the recommended basket; call inside the retailer's preferred window.
- **What to recommend:** SKUs at ≥ 0.8 of their purchase cycle that are in stock at the mapped distributor.
- **How much:** average monthly qty × (cycle ÷ 30) × trend (last ÷ previous, clipped 0.8-1.25),
  capped by distributor stock and by typical order value × 1.2 ("right-size, not up-size").
- **Cross-sell:** one per call, after the main order, from `Cross_Sell_Opportunity`, in stock only.
- **Escalate:** complaints, requests for a human, anything the tools cannot resolve.

## Data findings
Run `python -m scripts.plan_calls` to print them. Highlights: the brief's example retailer R001 is
Do-Not-Call; README row counts don't match the workbook; "today" is 2026-11-20; no box conversion;
"10 litre Saffola Gold" is ambiguous; purchase cycles are short relative to days since last order.
