# Marico AI Telecalling Agent (prototype)

An AI sales agent that calls a General Trade retailer, recommends products from their purchase
history, checks distributor stock, captures and validates an order, reads it back, gets explicit
confirmation and writes a structured order record.

**Design principle: the LLM talks; code owns the truth.** Prices, stock, units and order state are
enforced in Python, so the agent cannot oversell, guess units, confirm without a read-back,
promise discounts, or reveal purchase history before confirming who it is talking to.

## Status
- **M1 (done):** data layer, SKU search, recommendations, order state machine, tools, mock OMS, call queue.
- **M2 (done):** LLM providers with fallback (OpenRouter → Groq → Gemini), agent loop, text-mode call.
- **M3 (done):** scenario harness: 22 scenarios, an LLM plays the retailer, final state is checked.
- **M4 (in progress):** voice web app: Sarvam STT/TTS (Groq Whisper / edge-tts fallback), live panel.
- M5: latency + extras. M6: deck.

## Setup (Mac)
```bash
cd marico-agent
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env              # then paste your keys into .env
python -m pytest -q               # deterministic tests, no network
python -m scripts.plan_calls      # today's call queue + data findings
python -m scripts.cli_call R003   # type a call as the retailer (--provider groq,gemini = free only)
python -m scripts.spend           # OpenRouter spend so far
python -m tests.harness           # 22 scenario calls, LLM plays the retailer (~$0.08 OpenRouter)
uvicorn app.server:app --port 8000   # voice app: open http://localhost:8000 in Chrome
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
| `app/agent.py` | System prompt and the LLM ↔ tool loop for one call |
| `app/providers/llm.py` | LLM providers with fallback; rejects replies that leak tool calls into text |
| `app/server.py`, `web/index.html` | Voice web app: WebSocket call loop, live panel, call queue |
| `app/providers/stt.py`, `tts.py` | Speech: Sarvam first, Groq Whisper / edge-tts fallback; unclear audio flagged |
| `app/language.py` | Detects the language of each retailer turn; checks replies are in it |
| `app/metrics.py` | Per-call cost meter |
| `tests/harness.py` | Scenario harness (LLM retailer, final-state checks) |
| `app/oms.py` | SQLite mock OMS: orders, callbacks, complaints, escalations, DNC, insights |
| `tests/test_tools.py` | Unit tests mapped to the call scenarios (CS01-CS19) |
| `scripts/plan_calls.py` | Today's prioritised call list with reasons → `call_queue.csv` |

## Business logic (summary)
- **When to call:** skip Do-Not-Call; priority = urgency (days since last order ÷ purchase cycle,
  capped at 2) × value of the recommended basket; the top 30 (`CALLS_PER_DAY`) are called today,
  the rest later this week, inside each retailer's preferred window.
- **What to recommend:** the 3 most overdue products (past 1.0 × their purchase cycle) that are in
  stock at the mapped distributor.
- **How much:** last order × trend (last ÷ previous, clipped 0.8–1.25), capped by distributor stock.
  The most overdue product is always at full quantity; extra lines must fit under typical order
  value × 1.2 ("right-size, not up-size").
- **Cross-sell:** one per call, after the main order, from `Cross_Sell_Opportunity`, in stock only.
- **Escalate:** complaints, requests for a human, anything the tools cannot resolve.
- **Disclosure:** the agent (Asha) says it is Marico's AI sales assistant in its first sentence.

See `DECISIONS.md` for every design decision and why.

## Data findings
Run `python -m scripts.plan_calls` to print them. Highlights: the brief's example retailer R001 is
Do-Not-Call; README row counts don't match the workbook; "today" is 2026-11-20; no box conversion;
"10 litre Saffola Gold" is ambiguous; purchase cycles are short relative to days since last order.
