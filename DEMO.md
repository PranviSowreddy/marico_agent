# Demo script (about 5 minutes)

## Before you start (or before recording)
1. Terminal, in `marico-agent/`: `source .venv/bin/activate`
2. Start clean: `python -m scripts.reset_demo --yes`
3. Start the server: `uvicorn app.server:app --port 8000`
4. Chrome → `http://localhost:8000`, allow the microphone. Speakers on, at a level the mic won't pick up.
5. Untick **Hands-free mic**: use **Click to talk** (click, speak, click again). It's the most reliable for a recording.
6. Pick **R003 · Friends Provisions** in the drop-down. Keep **Voice** ticked.

## Call A: one order call that shows almost everything (about 3 minutes)
| # | You say (retailer) | What to point at |
|---|---|---|
| 1 | Press **Start call**. Asha: "…AI sales assistant… Friends Provisions से बात हो रही है ना?" | Says she's an AI; checks the shop first |
| 2 | "हाँ जी, बोलिए" | Tool log: shop verified; retailer card unlocks |
| 3 | Asha asks for two minutes → "हाँ, बोलिए" | Permission asked |
| 4 | Asha: "पिछली बार 15 पैक… अभी सिर्फ़ 13… margin ₹38…" → "हाँ, 13 भेज दो" | Due item, last order capped by stock, margin once |
| 5 | Next due item (Oats 1 kg) → "नहीं, अभी नहीं" | A no is respected and not offered again |
| 6 | "और 2 box Parachute 500 ml" | "Box" refused in the tool log → Asha asks how many packs |
| 7 | "24 पैक" | Added, acknowledged, "और कुछ?" |
| 8 | "Livon serum 100 ml भी" | Out of stock → in-stock 50 ml offered; lost demand logged → "नहीं, रहने दो" |
| 9 | "Can you give 5% discount?" | Polite no, request logged; replies switch to English |
| 10 | Cross-sell offered once → "No thanks" | One suggestion only |
| 11 | Read-back → "Make Parachute 20, not 24" | Order changes; a fresh read-back is required |
| 12 | Read-back again → "Yes, confirm" | Confirmed only after a yes; order JSON + WhatsApp preview appear |

## Then the tabs (about 2 minutes)
- **KPI strip** (top of the call page): orders, value, call length, AI cost per call, cost per order AI vs human.
- **Distributor alerts:** D005 · Saffola Gold 5 litre, stock 0, 6 retailers due, ₹63,140 at risk, restock about 77.
  The Livon Serum 100 ml request from Call A appears for D001.
- **Visit list:** complaints, requests for a person, high-value refusals, repeated stock-outs.
- **Today's call queue:** who to call, why, and R001 Sharma Traders skipped (Do-Not-Call).

## Surprise scenarios to rehearse (one short call each)
- Hindi → English: "Can you talk in English?"
- Out-of-stock: "Livon serum 100 ml, 5 packs"
- Complaint: "पिछली बार Saffola Gold 8 आए, 10 order किए थे"
- Quantity change: "10 भेज दो … नहीं, 15 कर दो"
- "10 boxes": Asha asks how many packs
- Refusal → callback: "आज नहीं चाहिए" → "कल 11 बजे call करना"

If voice misbehaves, type the same lines in the text box: same agent, same tools.
