# Asha: Marico AI telecalling agent (prototype)

Asha is a voice agent that calls a General Trade retailer, confirms it is speaking with the right
shop, proposes due products from purchase history, checks the distributor's stock, takes and
validates the order, reads it back, saves it only after an explicit yes, and writes a structured
order record for the distributor's system. It handles callbacks, complaints, discount requests,
Do-Not-Call requests and escalation to a person. Asha says she is Marico's AI sales assistant in
her first sentence.

**Design principle: the LLM talks; code owns the truth.** Identity, stock, units, quantities, the
read-back and the order are enforced in Python. If the model tries something invalid, the tool
refuses and says why, and the agent asks the retailer instead of guessing.

## Run it (Mac, about 5 minutes)
```bash
cd marico-agent
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env          # add OPENROUTER_API_KEY and SARVAM_API_KEY (GROQ/GEMINI optional fallbacks)
python -m pytest -q           # 427 tests, no network
uvicorn app.server:app --port 8000 --reload   # open http://localhost:8000 in Chrome, allow the mic
```
Tabs: **Call** · **Today's call queue** · **Distributor alerts** (stock-out early warning) · **Visit list** (field follow-ups).
A **KPI strip** on the call page shows orders, order value, average call length, AI cost per call and cost per order
(AI vs a human telecaller at an assumed ₹15 per call). After an order, a mock WhatsApp confirmation appears;
**Retailer gave a missed call** starts a callback. The retailer card shows the margin per pack (MRP − billing price),
which Asha mentions once.

Pick a retailer (R003 Friends Provisions is a good Hindi demo; R001 shows a Do-Not-Call refusal),
press **Start call** and talk. The right panel shows the retailer card, the live order, every tool
call (including refusals), the final order JSON and a cost meter. A text box works without a mic.

Other commands:
```bash
python -m scripts.plan_calls      # today's call queue with reasons + the data audit
python -m scripts.cli_call R003   # a typed call in the terminal
python -m tests.harness           # 24 scenario calls (21/22 baseline full run; ~$0.15 OpenRouter)
python -m scripts.spend           # OpenRouter spend so far
python -m scripts.reset_demo      # start a demo clean: clears orders, tasks, insights, call logs (keeps a backup)
HARNESS_RETAILER=openrouter,groq python -m tests.harness   # choose the simulated retailer's model for one run
LLM_ONLY=openrouter,groq,gemini uvicorn app.server:app --port 8000   # run on gpt-oss instead of Haiku
```

## Stack
| Layer | Choice | Fallback |
|---|---|---|
| Speech-to-text | Sarvam saaras:v4, fixed to the call's language (`mr-IN` for a Marathi call) | Groq Whisper |
| Language model | Claude Haiku 5.5 via OpenRouter (default since 9 Dec A/B) | gpt-oss-120b, Groq, Gemini |
| Text-to-speech | Sarvam bulbul v2 (voice "anushka"), streamed + disk-cached | edge-tts |
| Voice I/O | Browser mic with voice detection, FastAPI WebSocket | push-to-talk, text box |
| Data | Excel workbook loaded in memory (`app/data.py`) | swap for a DB/DMS behind the same module |
| Order record | JSON in SQLite (`app/oms.py`), same payload a DMS API would get | |

## Languages

Each call starts and stays in the retailer's preferred language (from the data). It changes only when the retailer explicitly asks ("speak in English", "मराठीत बोला"; `agent.resolve_language()`), never on what speech-to-text guesses. Each language other than Hindi and English is switched on by its line file in `data/`.

| Language | Status |
|---|---|
| Hindi, English | checked (lines in code) |
| Marathi, Telugu | checked (`marathi_lines.json`, `telugu_lines.json`) |
| Tamil, Kannada, Malayalam, Gujarati, Bengali, Odia, Punjabi, Assamese | **beta: native-speaker check pending** |

Assamese is spoken with the Bengali voice (Sarvam has no Assamese voice). The supervisor console shows a "beta" tag next to these languages.

## Code map
| File | What it does |
|---|---|
| `app/config.py` | Every business threshold and provider in one place ("today", due threshold, basket cap, capacity) |
| `app/data.py` | Loads the workbook; retailer → distributor → stock; data audit |
| `app/catalog.py` | Product search: synonyms, Devanagari, misheard brands ("did you mean"), sizes, "20 wala", total volume |
| `app/recommend.py` | Due-ness, quantities, basket cap, cross-sell, call queue, context card |
| `app/order.py` | Order state machine and validation (stock, units, read-back before confirm) |
| `app/tools.py` | The 18 tools the LLM can call and their guards; no discount tool by design |
| `app/agent.py` | System prompt, the LLM ↔ tool loop, code-made replies (read-back, confirmation, clarifications) |
| `app/language.py` | Line files, scripts, explicit switch requests in any script, voice from script (`language_for`) |
| `app/providers/` | LLM, speech-to-text and text-to-speech adapters with fallback |
| `app/server.py`, `web/index.html` | Voice web app and live panel |
| `tests/` | Unit tests per rule and per live-test bug; `harness.py` + `scenarios.yaml` for 24 scenario calls |

## Business logic
- **When to call:** due = days since last order ÷ purchase cycle ≥ 1.0. Priority = how overdue
  (capped at 2×) × recommended basket value. Top 30 a day (`CALLS_PER_DAY`), the rest later this week,
  inside the preferred calling window. Do-Not-Call and nothing-due retailers are skipped with a reason.
- **What:** the 3 most overdue products in stock at the mapped distributor, offered one at a time.
- **How much:** one number, last order capped by stock ("last time 15, only 13 in stock, shall I send
  13?"). The retailer decides. The trend-adjusted quantity sizes the basket and ranks calls.
- **Cross-sell:** once per call, after the order, from the retailer's cross-sell opportunity, in stock
  only, answered on a later turn; a no is final.
- **Escalate:** complaints, a request for a person (guaranteed in code), anything the tools can't answer;
  the ticket carries any pending order and the recent conversation.

Every design decision, with the reason and what changed after live testing: `DECISIONS.md`.

## Data findings
`python -m scripts.plan_calls` prints them: the brief's example retailer R001 is Do-Not-Call; the
workbook has 200 stock rows and 19 scenarios (README says 100 and 20); "today" is 20 Nov 2026 from
the data; 74% of retailer-product rows are past their purchase cycle; no box size exists; "10 litre
Saffola Gold" is ambiguous; 16 product-distributor pairs are out of stock.

## Limitations
- Browser voice, not a phone line; no barge-in (the mic pauses while Asha speaks).
- Languages: Hindi and English are built in; every other language is on because its line file exists in `data/<language>_lines.json`. Lines in languages marked **beta** were not yet checked by a native speaker.
- Stock is a snapshot; nothing is reserved. SQLite resets are fine for a demo.
- The human cost (₹15 per call) is an assumption: ₹20k salary × 1.5 overhead ÷ about 1,900 calls a month.
- Full AI call cost (STT + TTS + LLM): ~₹5.6 per measured long call (~₹5.2 with disk TTS cache; ₹2.05 avg across 21 live voice calls; LLM-only: ₹2.16 on Haiku); telephony per-minute and TRAI DLT/compliance costs are not included.
- Speech prices: Sarvam list prices verified 7 Dec 2026 (STT ₹30/hour; Bulbul v2 ₹15 per 10K characters; v3 was ₹30).
- The scenario harness uses an LLM as the retailer; real retailers will behave differently.
