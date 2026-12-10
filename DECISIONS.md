# Design decisions (M1-M2)

Each line: decision, why. Thresholds live in `app/config.py`.

## Business logic (M1)
| # | Decision | Why |
|---|---|---|
| 1 | "Today" = 2026-11-20 | Every history row and the stock snapshot point to that date |
| 2 | Due = days since last order ≥ 1.0 × purchase cycle (`DUE_THRESHOLD`) | "Their usual cycle is up" is easy to explain |
| 3 | Suggested qty = last order × trend (last ÷ previous, clipped 0.8–1.25), ≥ MOQ, ≤ distributor stock. The purchase cycle decides what is due and who is called first; the quantity comes from the last order | Anchors on what they actually bought. Avg monthly × cycle/30 was tried and suggested ~40% below the last order on this data (median 4.9 vs 8) |
| 4 | Top 3 most overdue in-stock products. The most overdue is always at full qty; the cap (typical order value × 1.2) only shrinks/drops the extra lines | Right-size, not up-size, without dropping the product that matters most |
| 5 | Call priority = min(max due ratio, 2) × recommended basket value; top `CALLS_PER_DAY` = 30 called today, rest later this week; DNC skipped | Data quirk (below) would otherwise let inflated ratios drive the ranking |
| 6 | Boxes/cartons/peti never converted (agent asks); dozen = 12; litres only to whole packs | No box size in the data (CS07) |
| 7 | Prices = distributor billing price; MRP only to match "20 wala" | What the retailer actually pays |
| 8 | One cross-sell per call, only after the main order, from `Cross_Sell_Opportunity`, in stock only, dropped if declined. New product → 3-unit trial; replenishment of a product they already buy → last order × trend | Non-pushy (CS14); same quantity rule everywhere |
| 9 | No discount tool exists | CS08 cannot fail |
| 10 | Any edit after read-back forces a new read-back | CS04, CS17 |
| 10a | Quantities must be positive whole numbers (code rejects anything else); turning "thoda zyada" into a number is blocked by the prompt, and the read-back is the backstop | Code can only check the number it receives |
| 11 | Every complaint creates a human escalation task | Humans resolve; AI records |
| 12 | DNC retailers never called; new DNC request saved as a task (flag in memory only) | No CRM in the prototype |

## LLM layer (M2)
| # | Decision | Why |
|---|---|---|
| 13 | One OpenAI-format client: OpenRouter (gpt-oss-120b) → Groq → Gemini | Fallback on errors/429; less code |
| 14 | OpenRouter pinned to Baseten, DeepInfra | Measured 8–9 Dec: Crusoe/Together ignored tool results; Cerebras wrote tool calls as text 6/6 |
| 15 | Reasoning effort "low" | Same accuracy as medium on the risky turns (10/10), ~2× faster |
| 16 | Replies containing tool-call text are rejected; retry once, then next provider | Prevented "order placed" being said when nothing was saved |
| 17 | Greeting turn has no tools; private context only after `verify_identity` | CS15, privacy by design |
| 18 | Warm greeting checks the shop ("Friends Provisions से बात हो रही है ना? आप कैसे हैं?"). History is unlocked only after a yes to that question or the shop's name (code-checked; "Hello" is not enough). Anyone at the shop can order. Wrong person only on a clear "wrong shop/number" | CS15 privacy; voice tests 9 Dec |
| 19 | Persona: Asha, female voice, **discloses she is an AI** in the greeting and whenever asked | Consent-based, compliant calling; trust over short-term order value |
| 20 | Full conversation history every turn | Reliability first in the prototype (cost: see deck notes) |
| 21 | Hindi in Devanagari, brand names in English | Correct TTS pronunciation |
| 22 | "Only add what the retailer agreed to" via prompt; read-back + explicit yes is the hard check | Code cannot tell what a "haan" agrees to |
| 23 | All providers down → agent apologises and asks to repeat; history kept | No crash mid-call |
| 24 | Speech cleaned (invisible Unicode, markdown, leaked tool text) before it is spoken | gpt-oss emits narrow no-break spaces and markdown |

## Changed after live voice tests (9 Dec)
| # | Decision | Why |
|---|---|---|
| 25 | Asha proposes ONE number for a due product: last order ("पिछली बार 9, इस बार भी 9?"); the retailer decides. No top-ups, no "to keep your stock full". The trend-based quantity still ranks calls and sizes the basket | "Add 7 more" confused testers; non-pushy |
| 26 | Retailer orders first; due-product suggestions only after "that's all"; each add acknowledged + "और कुछ?" | Let the customer lead |
| 27 | ~~Superseded by 54.~~ Hindi + English only. Sarvam STT fixed to the call language (hi-IN, codemix mode: Hindi in Devanagari, English in English); its language tag is ignored | Auto-detect labelled Hindi as Kannada/Bengali |
| 28 | ~~Superseded by 55.~~ Reply language switches only on an explicit request or a clear full sentence; short replies never switch | Tag-based switching flip-flopped |
| 29 | Empty audio in hands-free mode is ignored silently (low-confidence speech: see 55) | Background noise triggered "couldn't hear" |
| 30 | Pack size is not a quantity (code guard): "Saffola Gold 1 liter" never becomes 1 piece | Live test bug |
| 31 | Misheard brands ("safe oil", "parasoot") get "did you mean Saffola/Parachute?" from search + a per-turn hint; nothing added until confirmed | STT errors on brand names |
| 32 | A request for a human always creates an escalation task (code), not only when the LLM notices | Reliability (CS10) |
| 33 | Reply audio is synthesised per sentence in parallel and streamed; first-audio time logged per call | Latency (~1.5 s to first audio) |

## Deck notes
- **Data slide:** purchase cycles are short relative to days since last order: 74% of retailer-SKU rows
  are past their cycle (median 1.5×, max 10.8×). Response: due threshold as one setting, top 3 most
  overdue only, urgency capped at 2×, daily capacity. Per-SKU cycles not estimated (no previous-order date).
  Also: R001 (brief's example) is DNC; README row counts wrong; no box conversion; "10 litre Saffola Gold" ambiguous.
- **Scale/cost slide:** full measured AI call (STT + TTS + LLM) ≈ ₹8.6 (LLM-only: ₹2.16 on Haiku; ~₹0.50 on gpt-oss-120b at ~45k tokens/call → × 5 lakh calls ≈ ₹2.5 lakh/day LLM-only, ₹43 lakh/day full AI at prototype settings). Production: trim history (state summary + last N turns), prompt caching for the fixed system prompt + tools, small model for routine turns and the large one only for hard turns.
- **Ethics answer:** the agent says it is an AI up front; DNC respected; no discounts or invented scarcity;
  no history disclosed before identity is confirmed.

## Backlog: only after all 19 scenarios pass (in this order)
All numbers computed in code, never by the LLM.
1. **Margin per unit** (MRP − billing price) in the context card and search results: "Parachute 500 ml पे आपका मार्जिन ₹22 प्रति पीस है।"
2. **`repeat_last_order` tool**: adds last quantities, limited by stock, still followed by read-back.
3. **Honest low-stock alert** from real stock only ("सिर्फ 7 बचे हैं, अभी लॉक कर दूँ?") + **back-in-stock request** task for OOS items.
4. **Insights page**: lost demand by product/distributor, competitor mentions, discount requests, failed searches.

Already planned: cost-per-order meter, call-queue page, post-call outputs (WhatsApp-style confirmation, summary, escalation ticket).
Skipped: delivery dates (no data), festival greetings / loyalty points (invented), barge-in (risky).

## Model choice and final evidence (9 Dec)
| # | Decision | Why |
|---|---|---|
| 34 | Claude Haiku 5.5 (OpenRouter) is the default; gpt-oss-120b is the first fallback | A/B on the same 22 scenarios and the same simulated retailer: Haiku 14/22, gpt-oss 9/22; Haiku needed 21% fewer LLM calls (136 vs 172), so turn time is similar despite 1.36 s vs 0.91 s per call |
| 35 | The harness retailer is Haiku | gpt-oss-20b glued replies together and hung up mid-call, which measured the retailer, not Asha |
| 36 | Final run: 20/22 | Both misses were the simulated retailer leaving its script (CS09 asked not to be called again; CS18 never sent the garbled line); Asha's actions were correct |

## Sales tools added 9 Dec (feature freeze 18:00)
| # | Decision | Why |
|---|---|---|
| 37 | Distributor stock-out early warning (`app/insights.py`, Distributor alerts tab): lost demand from calls + retailers due to reorder vs stock, with sales at risk and a restock suggestion | Turns call data into supply-planning action |
| 38 | WhatsApp-style order confirmation written by code from the saved order, kept as an unsent outbox record | Retailer gets a written record that cannot disagree with the read-back |
| 39 | "Retailer gave a missed call" starts a callback with its own greeting; skips the permission question; DNC still blocks | Retailer-initiated contact |
| 40 | Field visit list from call outcomes (complaints, escalations, high-value refusals, repeated stock-outs); DNC retailers left out | People go where people matter |
| 41 | Complaint words "wrong"/"galat" count only about an order, never "wrong number" | A wrong-number call had been logged as a complaint |
| 42 | Harness injects the scripted lines a scenario is built on (CS05 English switch, CS18 garbled line) | The retailer model sometimes ignored its script |
| 43 | Final build: full run 21/22 (CS05 miss = retailer never switched language); with the switch injected, 22/22 | Evidence for the deck |
| 44 | A call outcome must be backed by its record: CALLBACK needs a booked callback, ESCALATED an escalation, DNC a Do-Not-Call record | Final run (CS04): the model ended a call as callback with nothing booked |
| 45 | Final full run (Haiku agent, gpt-oss-120b retailer): 21/22; after the fix, CS04 and four related scenarios 10/10 on rerun | Evidence for the deck |
| 46 | Discount asks are refused on the first ask and recorded by code; log_market_insight never fails and stores one row per kind | Live test 10 Dec: the logging tool crashed (argument clash), the first ask got "say that once more" and the second told the retailer the system was not accepting it |
| 47 | Speech never mentions the system, tools or errors (code removes such sentences), and never uses a name heard in the call (only "ji") | Same test; "owner's son" was transcribed "Honour Sun" and the agent said "Honour ji" |
| 48 | Regional affirmatives accepted at the shop check and yes/no questions (avunu, sare, ho, haa, aamaam, sari, howdu, "cheppandi") | "Avunu cheppandi" stalled the shop check |
| 49 | Complaints are logged by code before the LLM, so the turn needs one LLM round instead of two; confirmation starts with a short sentence so audio starts sooner | Exception turns took 4.5-4.9 s |
| 50 | A busy retailer is offered a callback at their usual time (midpoint of Preferred_Calling_Window: "tomorrow around 4 PM, your usual time?"); any time they say wins | Live test 10 Dec: the agent asked for a time with no suggestion |
| 51 | A request for a language the prototype cannot speak creates a "Call back in <language> (human)" task on the field visit list, and Asha says so honestly | Telugu request in the same test |
| 52 | Who is speaking ("owner's daughter") is not repeated back; Asha thanks them and continues | Same test |
| 53 | Final full run after all fixes (10 Dec): 21/22, CS04 now passes; the one miss (CS06) was the simulated retailer never voicing its complaint. CS06 now injects the complaint line (as CS05/CS18 do) and passed on rerun | Evidence for the deck |
| 54 | ~~Superseded by 64.~~ STT is Sarvam saaras:v4 with language_code="unknown": text in the spoken language's own script + language tag + confidence; no keyterm list. The tag is an input to code, never the decision. Voice per sentence from its script (language_for) | v4 tested live 10 Dec: Hindi, Telugu, Tamil, Marathi tagged correctly with confidence 1.0; keyterms pushed short Hindi into English |
| 55 | ~~Superseded by 64.~~ ~~Tightened by 63.~~ Reply language decided by agent.resolve_language() every turn, first rule wins: explicit request (any script) > unclear (conf < 0.45: no switch, "please repeat" in current language) > Devanagari (Hindi, or STT's Marathi; 1-2 words never switch) > other Indian script > Latin (romanised Hindi = Hindi; English needs 3+ real English words, or 2+ in two replies in a row; store/brand/unit/number words don't count) | Voice-test failures: "अभी बिज़ी" -> "I'm busy", "हाँ नेशनल स्टोर्स" -> "Yes, National Stores", "हां, कन्फर्म" tagged Marathi, "das" -> "10" tagged English: each flipped the call |
| 56 | A language is on when data/<language>_lines.json exists (Hindi/English built in): greeting, read-back, fixed lines, yes/no/number words, native-script brand words (catalog_words), filler lines. Without the file: polite human-callback handoff. Odia/Punjabi have no edge-tts fallback voice, so a Sarvam outage shows text only | One code path for 11 languages; native speakers own the wording |
| 57 | ~~Filler clips~~ removed (10 Dec): the microphone picked up Asha's own filler ("ஒரு நிமிஷம்") as the retailer's reply, and she answered herself; fillers also played on almost every turn | Live Tamil call R030 |
| 58 | Line files in data/ (10 Dec): Kannada, Malayalam, Gujarati, Bengali, Assamese added (Tamil, Odia, Punjabi pending). Romanised file words under 3 letters are not shared across calls ("aa" = yes in Malayalam, "no" = nine in Assamese). Native-script brand/unit words for these scripts in catalog.NATIVE_CATALOG_WORDS (spellings from live saaras:v4 output) | Native-script SKU search went from not_found to exact |
| 59 | Assamese is spoken with Sarvam's Bengali voice (same script; ৰ/ৱ mapped to র/ব) because Sarvam TTS has no Assamese voice (400) and edge-tts has none either; STT read it back correctly. Assamese vs Bengali text: Assamese-only letters ৰ/ৱ or the as-IN tag | Compromise until an Assamese voice exists |
| 60 | Finalize is a hard rule in code: "finalize / that's all / nothing else" (te ఫైనలైజ్ అంతే చాలు ఇంకేమీ వద్దు, hi bas / itna hi / final karo, mr बस एवढंच) with items in the order and no new quantity or product -> remaining due items and the cross-sell are skipped, read-back spoken by code (no LLM). After the read-back, "finalize" confirms | Telugu test call R033: finalize ignored twice (Livon offered, then a cross-sell) |
| 61 | Per-turn turn_stats (LLM calls, rewrite fired, models, agent time); the wrong-script rewrite runs at most once per turn | Telugu latency 4-5 s was output length (Telugu ~3x the tokens of Hindi: 498 vs 168 per call) and 2-3 LLM calls per turn, not rewrites (none fired) |
| 62 | After a discount refusal Asha asks ONE yes/no question; at read-back code says the file's refusal + the file's confirm question. A decline right after the refusal closes the call as DECLINED_PRICE with a "Discount request: follow up" visit-list task | Test call: "confirm, or another time?" either/or question; price objection had no follow-up |
| 63 | ~~Superseded by 64.~~ resolve_language, first rule wins: explicit switch phrase -> switch now; STT confidence < 0.8 -> no switch; <= 3 words or only yes/no/go-ahead/number words -> no switch; a language outside {preferred, Hindi, English} needs an explicit phrase (tag or script alone never); otherwise 2 consecutive confident turns in the new language. When not switching, yes/no/go-ahead words are still read in every language and script ("હો બોલો" mapped to "हो बोलो" = go-ahead) | Marathi voice call (City Kirana Store): "हो बोलो" came back as "હો બોલો" tagged Gujarati at 0.65 and the whole call switched to Gujarati |
| 64 | Language = retailer's preferred language; switch only on explicit request. Each call starts and stays in Preferred_Language from the data; it changes only when the retailer asks (any line file's switch_phrases, or a language name with a request cue: "English mein bolo", "speak in English", "मराठीत बोला"). No switching on the STT tag, confidence, script or consecutive turns. STT (saaras:v4) gets the call's current language code (mr-IN for R069; en-IN after "speak in English"), so replies come back in the right script; the STT tag is only logged (stt_tag_ignored). Yes/no/go-ahead/number words are still matched against every language file and script ("હો બોલો" = go-ahead in a Marathi call). Request cues include "speak / talk / in / please" as each script's STT writes them | Simpler and predictable; the Marathi call R069 switched to Gujarati on a mis-tagged "हो बोलो". Live check: call-language STT transliterates "Can you speak in English?" (కెన్ యు స్పీక్ ఇన్ ఇంగ్లీష్), which 6 of 11 languages missed until those cues were added |
| 65 | A confirmed item survives a language switch: Hindi "na" / "ना" counts as "no" only at the start of a short reply (not "bolo na"); a switch request is never an answer to an offer; the pending offer (session.pending_offer) is kept across switch turns; a clear yes/quantity to a re-offered product reopens it even if declined earlier | R034 Telugu call: "Hindi mein bolo na." marked Peanut Butter declined, then "4 पैकेटें भेज दीजिए" was refused (not_requested) and the item dropped |
| 66 | "Yes + finalize" adds the item on offer at the proposed quantity, then reads back (due items and cross-sell skipped). Asha never says an item could not be added: such sentences are removed, an add_failed_review task is raised silently, and she asks for the exact quantity instead | Same call: "అవును, ఆర్డర్ ఫైనలైజ్ చేయండి" ended with "couldn't add Peanut Butter, let's set it aside" |
| 67 | After an explicit language switch the reply starts with the new language's fixed switch_ack line (files; hi "ज़रूर।", en "Sure."), and the LLM is told not to acknowledge it again | The LLM wrote "पोस्ट के लिए ठीक है" as its Hindi acknowledgement |
