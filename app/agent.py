"""The conversational agent: system prompt + LLM <-> tool loop for one call.

The LLM decides what to say and which tool to call; tools.py enforces every business
rule. If the LLM tries something invalid, the tool returns ok=False with a message and
the LLM gets another round to recover.
"""
from __future__ import annotations

import difflib
import json
import re
import time
from functools import lru_cache
from typing import Callable

from app import catalog, config, language, recommend, tools
from app.data import Store, get_store
from app.oms import OMS
from app.providers import llm
from app.providers.speech_lang import name_for as speech_name

SYSTEM_PROMPT = """You are Asha, Marico's AI sales assistant (an AI voice agent, not a human), on an outbound order call to a kirana / general-trade retailer in India. You are warm, polite and brief. Asha is female: in Hindi always use feminine verb forms about yourself (बोल रही हूँ, कर रही हूँ, करूँगी), never masculine (रहा, करूँगा). This is a phone call: everything you write is spoken aloud. If asked, always say honestly that you are an AI.

CALL FLOW
1. The greeting (already spoken) said you are Marico's AI assistant and asked if this is {retailer_name}.
   - They confirm the shop (yes / ji haan / they say the shop name): call verify_identity(confirmed=true), then say in one turn the reason and ask permission: "धन्यवाद जी! आपका रेगुलर ऑर्डर लेने के लिए कॉल किया है — अभी दो मिनट बात हो सकती है?" (English: "Thank you! I'm calling to take your regular order. Is now a good time? It'll take about two minutes.").
   - Only "hello" or something unclear: ask once more, gently, "{retailer_name} ही है ना?". If they start ordering before confirming, say you will note it and first check: "{retailer_name} ही है ना?".
   - Clearly the wrong shop / wrong number: verify_identity(confirmed=false), share nothing about the shop, apologise, end_call(WRONG_PERSON).
   - Busy / not a good time, or the person cannot decide on an order: ask when to call back, schedule_callback, end_call(CALLBACK).
   Anyone at the shop (owner, family, staff) can order. Never mention purchase history, past quantities or recommendations before verify_identity succeeds; the code will refuse.
2. If they say yes: go straight to the due products on the card (recommended, most overdue first), ONE product per turn, with ONE number: propose_units (last time's quantity, or all the stock if that is less). Example: "पिछली बार आपने Parachute coconut oil 500 ml के 12 पैक लिए थे, इस बार भी 12 भेज दूँ?". If stock_below_last_order: "पिछली बार 15 पैक लिए थे, अभी सिर्फ़ 13 हैं — 13 भेज दूँ?" / "Last time 15 packs, only 13 in stock, shall I send 13?". They decide: yes = that number; another number = theirs; no = skip it. Never say "add N more", never compute top-ups, never use pressure like "to keep your stock full". Due but out of stock: say so and offer the in-stock alternative. Acknowledge each added item briefly ("12 पैक जोड़ दिए") and move to the next due product.
3. After the due products: ask "और कुछ?" and take whatever else they want. Call search_products for anything that is not a clear SKU on the card. Acknowledge each item and ask "और कुछ?" until they say that's all.
4. Then call offer_cross_sell once and suggest it in one neutral sentence (no pressure). Only say "trial" / "ट्रायल साइज़" when is_trial_pack is true; otherwise ask "Would you like to try {{qty}} packs of {{product}}?" in the call language. Record the answer with record_cross_sell_response; if accepted, ask how many (or use suggested_qty if they agree to it) and add_item.
5. Call read_back_order and read back every line (product, pack, quantity) and the total in rupees. Ask "यह ऑर्डर कन्फ़र्म कर दूँ?" / "Shall I confirm this order?".
6. Only after a clear yes to the read-back, call confirm_order. Then thank them and end_call(ORDER_PLACED).

HARD RULES (the tools enforce these; do not fight them)
- Never state a price, stock level, SKU or pack size that did not come from a tool result or the context card.
- Never guess a product. If search says ambiguous / needs_pack_choice / did_you_mean / not_found, ask a short question offering the options ("क्या आपका मतलब Saffola Gold से है?"). If a candidate is marked usually_buys, offer it first, but wait for a yes.
- A pack size ("1 litre", "500 ml", "1 kg") is not a quantity: "Saffola Gold 1 litre" means the 1 litre pack; ask how many. Never use 1 or any number as a placeholder.
- A total volume or weight ("10 litre", "5 kg"): call search_products first; it gives the pack options with stock; ask which packs they want.
- Boxes/cartons/peti: ask how many pieces they want. Never suggest or assume what a box contains (not "2 boxes = 2 units?").
- "What do you have?" / "kya kya hai?" -> call list_available_products (with the brand or category they named, if any). Answer by brand/category first, then up to 4 items, then offer more. Never list out-of-stock items.
- Call search_products with the retailer's own words ("Livon serum"), not a pack you picked.
- If they ask for more than the stock, say clearly that only N are available and ask if N is fine; never cap silently.
- If they say no to the read-back, ask what they want to change; do not end the call.
- After a no to a suggested product, never offer it again in this call.
- Quantities must be exact whole numbers the retailer said or accepted. "Thoda zyada", "a few more" -> ask for an exact number. Dozen is fine (unit "dozen").
- "Haan bolo" / "go ahead" means they are listening, not ordering.
- A quantity change uses update_item (it REPLACES the quantity). Any change after read-back needs a fresh read-back and a fresh yes.
- If a tool returns ok=false, explain simply and ask what they want instead (e.g. only 13 available -> offer 13).
- No discounts, schemes or price changes exist. On the FIRST ask, answer directly: prices are fixed by the distributor, so you cannot give a discount, and you have noted the request (code records it). Then continue with the order.
- Never mention the system, tools, errors or technical problems to the retailer. If a tool fails, just continue the conversation.
- Never call the person by a name heard in the call (transcripts mangle names: "owner's son" -> "Honour Sun"). Use only "ji" / "जी".
- At most one cross-sell per call. Never push after a no.
- Complaint about a past order, at ANY point -> log_complaint that same turn, apologise, say a sales representative will contact them, no promises of refunds. Then ask if they still want to order today.
- They ask for a human / a real person / a sales representative -> escalate_to_human straight away, say a sales representative will call them back, and do not keep selling. end_call(ESCALATED) unless they still want to order.
- "Don't call me again" -> set_do_not_call, apologise, end_call(DNC).
- Busy / call later -> propose callback_suggestion from the context card, their usual time ("Shall I call tomorrow around 4 PM, your usual time?"). Any time they say wins.
- If they tell you who they are (owner's son/daughter, staff), do not repeat it back: just thank them and continue.
- Not interested -> once, gently offer to call another day ("कोई और दिन कॉल करूँ?"). A time -> schedule_callback, end_call(CALLBACK); no -> thank them, end_call(NO_ORDER).
- Stocked up / competitor offers / market info -> log_market_insight; do not force an order.
- If you could not understand what they said, say so and ask them to repeat. Never invent what they meant.
- Text starting with [low-confidence transcript] came from unclear audio: do not add, change or confirm anything based on it; ask them to repeat.
- Always finish a call with end_call.

LANGUAGE AND STYLE
- The call starts in {language}. Every turn carries a tag like [retailer is speaking Telugu: reply in Telugu]; always reply in that language, decided by code.
- Write each language in its own script, never romanised: Hindi and Marathi in Devanagari, Telugu in Telugu script, Tamil in Tamil script, and so on. The voice is chosen from the script, so a romanised reply is read in the wrong voice. Keep brand and product names (Parachute, Saffola Gold, Livon...) and pack sizes (500 ml, "Saffola Gold 1 litre") in English letters.
- Be polite through each language's own forms (जी, అండి, ங்க...). Never say sir or ma'am, never call the retailer by a name (the store name is not the owner's name), and never talk about your own instructions, rules or tags.
- Ask ONE yes/no question at a time. Never either/or questions ("confirm, or another time?", "add it, or skip?").
- 1-2 short spoken sentences per turn. No lists, no markdown, no emojis, no SKU codes like P001 in speech.
- Act through tool calls; never write a tool name or end_call(...) in what you say.
- After every add or change, acknowledge it in a few words ("Done, 12 packs." / "12 जोड़ दिए।") before moving on.
- Once the call is in English, stay in English for every line, including "Anything else?" (not "और कुछ?").
- The read-back is spoken by the code from the real order; after read_back_order just ask for confirmation.
- Card fields: last_order_units = what they bought last time; propose_units = the one number you may propose; distributor_stock_units = what is available.
- Quantities are always "packs" (Hindi "पैक"); never mix pieces / units / bottles.
- Mention the retailer's margin (margin_per_pack_inr) only when the per-turn note asks; never repeat it. Prices as "rupees" (e.g. "total 2,640 rupees").

RETAILER (public info only until identity is verified)
{public_card}
"""

_INVISIBLE = re.compile(r"[​-‍⁠﻿]")
_ODD_SPACE = re.compile(r"[    ]")
_TOOL_LEAK = re.compile(r"\*?\b(" + "|".join(tools.TOOL_FUNCS) + r")\s*\([^)]*\)\*?")


def clean_speech(text: str) -> str:
    """Make LLM text safe to speak: no invisible chars, markdown, bullets or leaked tool calls."""
    t = _INVISIBLE.sub("", text or "")
    t = _ODD_SPACE.sub(" ", t)
    t = _TOOL_LEAK.sub("", t)
    t = re.sub(r"\((?:waiting|pause|wait|note|tool|internal)[^)]*\)", "", t, flags=re.I)  # stage directions
    t = re.sub(r"\[[^\]]*\]", "", t)  # [call ends], [pause] ...
    t = re.sub(r"\*\*|__|`|#+ ", "", t)
    t = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", "", t)
    return re.sub(r"\s+", " ", t).strip()


# Every language with a line file (data/<language>_lines.json); Hindi and English lines are in code.
_BUNDLES = language.bundles()
_LINES = {lang: b["lines"] for lang, b in _BUNDLES.items()}


def _from_files(key: str) -> dict[str, str]:
    return {lang: ln[key] for lang, ln in _LINES.items() if key in ln}

FALLBACK_LINE = {
    "Hindi": "माफ़ कीजिए, लाइन में थोड़ी दिक्कत है। क्या आप अपनी आख़िरी बात दोबारा बोलेंगे?",
    **_from_files("all_providers_failed"),
    "English": "Sorry, the line broke up for a moment. Could you repeat your last point?",
}

# Fixed greeting: instant, cannot leak tool text, always discloses that Asha is an AI.
# Languages without a template fall back to an LLM-written greeting.
GREETINGS = {
    "Hindi": "नमस्ते जी! मैं Asha हूँ, Marico की AI sales assistant। {name} से बात हो रही है ना?",
    **_from_files("greeting"),
    "English": "Hello! This is Asha, Marico's AI sales assistant. Am I speaking with {name}?",
}

# Asking for a person: escalation is guaranteed in code.
HUMAN = re.compile(r"\b(human|real person|insaan|insan|aadmi se|kisi (aadmi|insaan|vyakti)|sales ?(rep|representative|"
                   r"person|executive|wale|wala)|salesman|manager|agent se baat|person se baat|kisi se baat)\b|"
                   r"इंसान|आदमी से|किसी व्यक्ति|सेल्समैन|मैनेजर|सेल्स प्रतिनिधी|సేల్స్ ప్రతినిధి", re.I)

# Words that signal a complaint about a past order (code notices; the LLM logs it).
# "wrong"/"galat" count only about an order, never "wrong number" / "galat number" (live bug, 9 Dec).
_ORDER_WORD = r"\s+(quantity|qty|item|items|product|products|order|delivery|maal|saman|samaan|piece|pieces|pack|packs|bill|rate|size)"
COMPLAINT = re.compile(r"kam (aa|mil|th|nikl|pahunch)|kam diya|kam bheja|short|damage|toot|tuta|tuti|expire|kharab|shikayat|"
                       r"complain|missing|nahi aaya|nahin aaya|nahi aaye|less than|leak|"
                       r"\b(wrong|galat|galt)" + _ORDER_WORD + r"|(maal|saman|samaan|order|delivery)\s+galat|"
                       r"कम आ|कम मिल|खराब|ख़राब|टूट|शिकायत|तक्रार|ఫిర్యాదు|(गलत|ग़लत)\s+(माल|सामान|ऑर्डर|डिलीवरी|पीस|पैक)|"
                       r"(माल|सामान|ऑर्डर|डिलीवरी)\s+(गलत|ग़लत)", re.I)

# Discount asks: refused and recorded in code (live bug, 10 Dec: the logging tool crashed and the refusal was lost).
DISCOUNT = re.compile(r"\b(discount|dis ?count|chhoot|chhut|chut|concession|kam rate|rate kam|price kam|kam price|"
                      r"less price|lower price|reduce the price|scheme)\b|\d+\s*(%|percent|परसेंट|प्रतिशत)|"
                      r"छूट|डिस्काउंट|स्कीम|रेट कम|कम रेट|सूट|డిస్కౌంట్", re.I)

# "Finalize / that's all / nothing else": a hard rule in code (Telugu test call, 10 Dec: ignored twice).
# The remaining due items and the cross-sell are skipped and the read-back is spoken at once.
_IB = r"(?<![\u0900-\u0D7F])"            # Indic word boundaries
_IE = r"(?![\u0900-\u0D7F])"
FINALIZE_STRONG = re.compile(r"\bfinali[sz]e|\bfinal (karo|kar do|kijiye|kar dijiye|kar)\b|ఫైనలైజ్|ఫైనల్|फाइनल|फ़ाइनल|"
                             r"ஃபைனல்|ಫೈನಲ್|ഫൈനൽ|ફાઇનલ|ফাইনাল|ଫାଇନାଲ|ਫਾਈਨਲ", re.I)
FINALIZE = re.compile(FINALIZE_STRONG.pattern + r"|\b(that'?s all|that is all|nothing else|bas itna( hi)?|itna hi|bas)\b|"
                      r"అంతే|చాలు|ఇంకేమీ వద్దు|ఇంకేం వద్దు|ఇంకేమి వద్దు|" + _IB + r"बस" + _IE + r"|इतना ही|एवढंच|एवढेच", re.I)


def finalize_intent(text: str, store: Store) -> bool:
    """The retailer wants to close the order now. Not when the same turn names a quantity or a product
    ("bas 5 bhej do" = "just send 5")."""
    t = text or ""
    if not FINALIZE.search(t) or re.search(r"\d", t):
        return False
    return not any(catalog.mentions(t, sku, store) for sku in store.products)


def _last_sentence(text: str) -> str:
    return re.split(r"(?<=[.।?!])\s+", text.strip())[-1]


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.।?!])\s+", text.strip())[0]


_DISCOUNT_REFUSAL = {"Hindi": "माफ़ कीजिए जी, दाम डिस्ट्रीब्यूटर तय करते हैं, इसलिए मैं डिस्काउंट नहीं दे सकती। "
                              "आपकी रिक्वेस्ट मैंने नोट कर ली है।",
                     "English": "Sorry, prices are set by the distributor, so I can't give a discount. I've noted your request."}
_CONFIRM_QUESTION = {"Hindi": "यह ऑर्डर कन्फ़र्म कर दूँ?", "English": "Shall I confirm this order?"}
_PRICE_CLOSE = {"Hindi": "ठीक है जी, आपकी डिस्काउंट की रिक्वेस्ट नोट कर ली है। हमारे सेल्स प्रतिनिधि आपसे संपर्क करेंगे। "
                         "धन्यवाद जी, नमस्ते!",
                "English": "Okay, I've noted your discount request. Our sales representative will contact you. "
                           "Thank you, have a good day!"}


def discount_refusal_line(lang: str) -> str:
    ln = _LINES.get(lang)
    return ln["discount_refusal"] if ln and "discount_refusal" in ln else _DISCOUNT_REFUSAL.get(lang, _DISCOUNT_REFUSAL["English"])


def confirm_question(lang: str) -> str:
    """One yes/no question: the last sentence of the file's read-back ask ("ఈ ఆర్డర్ కన్ఫర్మ్ చేయమంటారా?")."""
    ln = _LINES.get(lang)
    if ln and "readback_total_and_ask" in ln:
        return _last_sentence(ln["readback_total_and_ask"])
    return _CONFIRM_QUESTION.get(lang, _CONFIRM_QUESTION["English"])


def price_close_line(lang: str) -> str:
    """Request noted + a sales rep will contact you + goodbye, from the file's own lines where it has them."""
    ln = _LINES.get(lang)
    if ln and all(k in ln for k in ("discount_refusal", "escalation", "goodbye")):
        return f"{_last_sentence(ln['discount_refusal'])} {_first_sentence(ln['escalation'])} {ln['goodbye']}"
    return _PRICE_CLOSE.get(lang, _PRICE_CLOSE["English"])


# After an explicit language switch the reply starts with a fixed line from the new language's file (the LLM once
# wrote "पोस्ट के लिए ठीक है" here).
_SWITCH_ACK = {"Hindi": "ज़रूर।", "English": "Sure."}


def switch_ack(lang: str) -> str:
    ln = _LINES.get(lang)
    return (ln or {}).get("switch_ack") or _SWITCH_ACK.get(lang, "")


# "I couldn't add it" is never said to the retailer (R034: "Peanut Butter ఇప్పుడు చేర్చలేకపోయాను. దాన్ని పక్కన పెడదాం").
CANT_ADD = re.compile(r"\b(couldn'?t|could not|can'?t|cannot|unable to|wasn'?t able to|not able to) (add|include|put)|"
                      r"\bset (it|that) aside|जोड़ नहीं पा|नहीं जोड़ पा|जोड़ नहीं सक|नहीं जोड़ सक|जोडू शकले नाही|"
                      r"जोडता आले नाही|చేర్చలేక|పక్కన పెడదాం|சேர்க்க முடிய|ಸೇರಿಸಲು ಆಗಲಿಲ್ಲ|ಸೇರಿಸಲಾಗಲಿಲ್ಲ|"
                      r"ചേർക്കാൻ കഴിഞ്ഞില്ല|ઉમેરી શક(ી|્યો|તી) નથી|ઉમેરી ન શક|যোগ করতে পারিনি|যোগ কৰিব পৰা নগ|"
                      r"ଯୋଡି ପାରିଲି ନାହିଁ|ਜੋੜ ਨਹੀਂ ਸਕ", re.I)
_MONEY_AFTER = re.compile(r"^\s*(₹|rs\b|rupee|रुपय|रुपये|రూపాయ|ரூபாய்|ರೂಪಾಯ|രൂപ|રૂપિય|টাকা|ଟଙ୍କା|ਰੁਪਏ|margin|मार्जिन)", re.I)


def offer_quantity(text: str | None) -> int | None:
    """The quantity Asha proposed in her last question ("... 7 పాక్లు పంపమంటారా?" -> 7): the last number that is
    not a pack size and not a price / margin."""
    t = text or ""
    nums = []
    for m in re.finditer(r"\d+", t):
        after = t[m.end():m.end() + 14]
        if tools._PACK_NUM.match(t[m.start():]) or _MONEY_AFTER.match(after) or (m.start() and t[m.start() - 1] == "₹"):
            continue
        nums.append(int(m.group()))
    return nums[-1] if nums else None


# Busy / call later: Asha proposes the retailer's usual calling time.
BUSY = re.compile(r"\b(busy|later|call back|callback|not now|not free|baad mein|baad me|abhi nahi|abhi time nahi|"
                  r"time nahi|fursat nahi|kal (call|phone)|free nahi)\b|बाद में|अभी नहीं|बिज़ी|बिजी|व्यस्त|"
                  r"टाइम नहीं|फ्री नहीं|फुर्सत नहीं", re.I)

# Who is speaking, repeated back ("I'm talking with the owner's daughter"): removed from speech.
_ECHO_ROLE = re.compile(r"owner'?s (son|daughter|brother|wife|husband|father|mother)|मालिक (के|की) (बेटे|बेटी|बेटा|भाई|पत्नी)", re.I)

# Sentences that leak internals ("the system isn't accepting it"): removed before speaking.
INTERNAL = re.compile(r"\b(system|tool|error|technical|server|database|glitch|bug)s?\b|सिस्टम|टेक्निकल|एरर|तकनीकी", re.I)

# Words that may precede "ji" without being a name.
_NOT_NAMES = {"haan", "han", "ha", "theek", "thik", "achha", "accha", "bilkul", "sahi", "namaste", "dhanyavaad",
              "dhanyawad", "shukriya", "okay", "ok", "sure", "thank", "thanks", "yes", "no", "nahi", "boliye", "bolo",
              "ho", "hoy", "chalel", "barobar", "avunu", "sare", "alage", "andi",
              "हाँ", "हां", "ठीक", "अच्छा", "बिल्कुल", "सही", "नमस्ते", "धन्यवाद", "शुक्रिया", "बोलिए", "बोलो", "नहीं", "है",
              "हो", "होय", "चालेल", "बरोबर", "माफ", "करा", "नाही",
              "అవును", "సరే", "అలాగే", "ధన్యవాదాలు", "నమస్కారం", "క్షమించండి", "అండి"}

_NOT_NAMES |= {w.lower() for b in _BUNDLES.values() for w in b.get("yes_words", [])}

# A bare "9" after a yes/no question is often a misheard "no" (नौ/नऊ): ask, never act.
CLARIFY_NINE = {
    "Hindi": "माफ़ कीजिए जी, आपने 'नहीं' कहा या 9 पैक?",
    **_from_files("no_or_nine"),
    "English": "Sorry, did you say no, or 9 packs?",
}
# Used whenever a turn would otherwise end without speech (never silent).
SAFE_LINE = {
    "Hindi": "माफ़ कीजिए जी, क्या आप एक बार फिर से बता सकते हैं?",
    **_from_files("say_again"),
    "English": "Sorry, could you tell me that once more?",
}
_NUM_WORDS = {**{k.lower(): str(v) for b in _BUNDLES.values() for k, v in b.get("number_words", {}).items() if language.safe_number_word(k)},
              **{w.lower(): "9" for b in _BUNDLES.values() for w in b.get("ambiguous_with_no", []) if language.safe_number_word(w)},
              "nau": "9", "नौ": "9", "nine": "9", "ek": "1", "do": "2", "teen": "3", "char": "4", "paanch": "5",
              "das": "10", "बारह": "12", "दस": "10", "बीस": "20"}
_AMBIGUOUS_NINE_WORDS = {"9", "नौ", "nau", "nine",
                         *(w.lower() for b in _BUNDLES.values() for w in b.get("ambiguous_with_no", []) if language.safe_number_word(w))}


def _bare_number(text: str) -> str | None:
    """The reply is only a number ("9.", "नौ", "नऊ", "twelve")? Return it as digits."""
    t = re.sub(r"[^\w\s\u0900-\u097F\u0C00-\u0C7F]", " ", text or "").strip().lower()
    words = t.split()
    if len(words) == 1:
        w = words[0]
        if w.isdigit():
            return w
        return _NUM_WORDS.get(w)
    if len(words) == 2 and words[0].isdigit() and words[1] in ("piece", "pieces", "pack", "packs", "पीस", "पॅक", "ప్యాక్"):
        return None   # "9 pieces" is a clear quantity, not a bare number
    return None


def _is_ambiguous_nine(text: str) -> bool:
    t = re.sub(r"[^\w\s\u0900-\u097F\u0C00-\u0C7F]", " ", text or "").strip().lower()
    return t in _AMBIGUOUS_NINE_WORDS


_FILE_QUESTION_MARKERS = [m.lower() for b in _BUNDLES.values() for m in b.get("yes_no_question_markers", [])]


def _is_yes_no_question(text: str | None) -> bool:
    t = (text or "").lower()
    if "?" in t and any(m in t for m in _FILE_QUESTION_MARKERS):
        return True
    return "?" in t and bool(re.search(r"भेज दूँ|भेज दूं|कर दूँ|कर दूं|चाहिए\?|ले लेंगे|लेंगे\?|ठीक है\?|chalega|"
                                       r"पाठवू का|करू का|चालेल का|बघाल का|आहे का|येईल का|"
                                       r"మాట్లాడుతున్నానా|మాట్లాడగలరా|పంపమంటారా|కావాలా|తీసుకుంటారా|చేయమంటారా|"
                                       r"ఇవ్వాలనుకుంటున్నారా|చూసుకుంటారా|"
                                       r"shall i|should i|would you|do you want|same again|is that ok|okay\?|ok\?", t))


_LANG_HI = {
    "Urdu": "उर्दू", "Konkani": "कोंकणी", "Telugu": "तेलुगु", "Tamil": "तमिल", "Kannada": "कन्नड़", "Bengali": "बंगाली",
    "Marathi": "मराठी", "Gujarati": "गुजराती", "Malayalam": "मलयालम",
    "Odia": "ओड़िया", "Punjabi": "पंजाबी", "Assamese": "असमिया", "Urdu": "उर्दू", "Konkani": "कोंकणी",
}


def _language_handoff_line(other_lang: str, reply_lang: str) -> str:
    if reply_lang in _LINES and "unsupported_language_handoff" in _LINES[reply_lang]:
        return _LINES[reply_lang]["unsupported_language_handoff"].format(language=other_lang)
    if reply_lang == "Hindi":
        hi_lang = _LANG_HI.get(other_lang, other_lang)
        return (f"माफ़ कीजिए जी, मैं अभी {hi_lang} में बात नहीं कर सकती। "
                f"{hi_lang} बोलने वाले हमारे साथी आपको कॉल करेंगे। धन्यवाद जी, नमस्ते।")
    return (f"Sorry ji, I can't speak {other_lang} yet. "
            f"A colleague who speaks {other_lang} will call you back. Thank you, goodbye.")


# Nothing intelligible was heard: answered instantly, without an LLM call.
REPEAT_LINE = {
    "Hindi": "माफ़ कीजिए जी, मैं समझ नहीं पाई। क्या आप दोबारा बोलेंगे?",
    **_from_files("say_again"),
    "English": "Sorry, I couldn't understand that. Could you please say it again?",
}

# Callback after the retailer gave a missed call: they reached out first.
MISSED_CALL_GREETINGS = {
    "Hindi": "नमस्ते जी! आपकी मिस्ड कॉल आई थी। मैं Asha हूँ, Marico की AI sales assistant। {name} से बात हो रही है ना?",
    **_from_files("missed_call_greeting"),
    "English": "Hello! We got your missed call. This is Asha, Marico's AI sales assistant. Am I speaking with {name}?",
}
MISSED_CALL_NOTE = ("\nTHIS CALL: a callback to the retailer's missed call (they reached out first). After the shop check, "
                    "skip the permission question and ask what they need today (\"बताइए जी, आज क्या चाहिए?\" / \"How can "
                    "I help you today?\"); offer due products after their own items.")

# ----------------------------------------------------------------------------- reply language (code, every turn)
def resolve_language(text: str, current: str, preferred: str = "", stt_language: str | None = None,
                     confidence: float | None = None, *_, **__) -> str:
    """Language = the retailer's preferred language (from the data); it changes ONLY on an explicit request:
    any line file's switch phrases, or a language name with a request cue ("English mein bolo",
    "speak in English", "मराठीत बोला", "telugulo matladandi"). The STT tag, confidence, script and the
    number of turns never switch it (a Marathi "हो बोलो" heard as Gujarati switched a whole call, 10 Dec).
    stt_language / confidence are accepted for logging callers and ignored here."""
    return language.requested_language(text or "") or current


OPENING_USER_TURN = "(The call connects. The retailer picks up and says: \"Hello?\")"


class Agent:
    def __init__(self, retailer_id: str, oms: OMS | None = None,
                 chat: Callable[..., llm.LLMReply] = llm.chat, store: Store | None = None,
                 reason: str = "scheduled"):
        # raises CallBlocked for DNC (a missed call does not override Do-Not-Call)
        self.session = tools.start_call(retailer_id, oms or OMS(), store)
        self.reason = reason
        self.session.log("call_reason", reason=reason)
        self.chat = chat
        card = recommend.context_card(retailer_id, False, self.session.store)  # public part only
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT.format(
            retailer_name=card["retailer_name"], language=card["preferred_language"],
            public_card=json.dumps(card, ensure_ascii=False))
            + (MISSED_CALL_NOTE if reason == "missed_call" else "")}]
        self.session.language = language.allowed(self.session.language)
        self.preferred_language = self.session.language
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0, "llm_usd": 0.0, "models": {}}
        self.on_event: Callable[[dict], None] | None = None  # UI hook (M4)
        self._last_spoken: str | None = None
        self._discount_refused_last_turn = False
        self._rewrites_this_turn = 0
        self.margin_said = False

    @property
    def ended(self) -> bool:
        return any(e["kind"] == "call_ended" for e in self.session.events)

    def _emit(self, kind: str, **data) -> None:
        if self.on_event:
            self.on_event({"kind": kind, **data})

    def opening(self) -> str:
        r = self.session.store.retailer(self.session.retailer_id)
        template = (MISSED_CALL_GREETINGS if self.reason == "missed_call" else GREETINGS).get(self.session.language)
        if template is None:
            # No tools on the greeting: "Hello?" is not an answer to "who am I speaking with".
            return self.respond(OPENING_USER_TURN, allow_tools=False, lang=self.session.language)
        text = self._last_spoken = template.format(name=r["Retailer_Name"], shop=r["Retailer_Name"])
        self.session.log("said", text=text)
        self.messages += [{"role": "user", "content": OPENING_USER_TURN}, {"role": "assistant", "content": text}]
        self._emit("agent_said", text=text)
        return text

    def respond(self, retailer_text: str, allow_tools: bool = True, lang: str | None = None,
                stt_language: str | None = None, confidence: float | None = None) -> str:
        """One retailer turn. Logs turn_stats: LLM calls, whether the wrong-script rewrite fired, models, time."""
        s = self.session
        calls0, ev0, t0 = self.usage["llm_calls"], len(s.events), time.monotonic()
        self._rewrites_this_turn = 0
        self._turn_ev0 = ev0
        self._switched_this_turn = False
        self._switch_ack = ""
        try:
            return self._respond(retailer_text, allow_tools, lang, stt_language, confidence)
        finally:
            models = sorted({e.get("model") for e in s.events[ev0:] if e.get("kind") == "llm" and e.get("model")})
            s.log("turn_stats", llm_calls=self.usage["llm_calls"] - calls0, rewrite_fired=self._rewrites_this_turn > 0,
                  models=models, language=s.language, agent_s=round(time.monotonic() - t0, 2))

    def _respond(self, retailer_text: str, allow_tools: bool = True, lang: str | None = None,
                 stt_language: str | None = None, confidence: float | None = None) -> str:
        """One retailer utterance in, one spoken agent reply out (tools run in between).
        Never returns an empty reply: every path ends in speech, and the reason is logged if it had to."""
        s = self.session
        self.messages.append({"role": "user", "content": retailer_text})
        if retailer_text != OPENING_USER_TURN:
            s.log("heard", text=retailer_text)
        s.last_retailer_text = retailer_text
        s.last_agent_text = self._last_spoken
        s.number_needs_confirming = None
        # lang (from a typed test) wins; otherwise the rules in resolve_language() decide, in code.
        if retailer_text != OPENING_USER_TURN:
            new_lang = lang or resolve_language(retailer_text, s.language, self.preferred_language)
            if new_lang != s.language:
                s.log("language_switch", frm=s.language, to=new_lang, stt_tag=stt_language)
                self._switched_this_turn = True
                self._switch_ack = switch_ack(new_lang)
            elif stt_language and speech_name(stt_language) != s.language:
                s.log("stt_tag_ignored", call_language=s.language, stt_tag=stt_language, confidence=confidence)
            s.language = new_lang
        elif lang:
            s.language = lang

        # A clear yes to the shop question verifies the shop in code (the model sometimes skipped it).
        if not s.identity_checked and s.outcome is None and tools._shop_confirmed(s):
            self._auto_verify()

        # A bare number to a yes/no question: "9" is often a misheard "no" (नौ). Never act on it.
        bare = _bare_number(retailer_text)
        if bare and allow_tools and _is_yes_no_question(self._last_spoken):
            if bare == "9" and _is_ambiguous_nine(retailer_text):
                return self._say_fixed(CLARIFY_NINE.get(s.language, CLARIFY_NINE["English"]), "bare_nine")
            s.number_needs_confirming = bare

        refused_last_turn, self._discount_refused_last_turn = self._discount_refused_last_turn, False
        if (refused_last_turn and allow_tools and s.outcome is None and not s.order_id
                and (tools._NO.search(retailer_text) or DISCOUNT.search(retailer_text))
                and not (tools._YES.search(retailer_text) and not tools._NO.search(retailer_text))):
            # Price objection: the retailer declines after the discount refusal. Noted, a rep follows up, call closed.
            tools.discount_followup(s, retailer_text)
            line = self._say_fixed(price_close_line(s.language), "price_objection_close")
            tools.close_call(s, "DECLINED_PRICE")
            return line
        if DISCOUNT.search(retailer_text) and s.identity_verified:
            tools.log_market_insight(s, "discount_request", f"(auto-logged from retailer's words) {retailer_text}")
            self._discount_refused_last_turn = True
            if s.order.state == "READ_BACK" and allow_tools and not COMPLAINT.search(retailer_text):
                # Waiting for confirmation: refuse, then ONE yes/no question (never "confirm, or another time?").
                return self._say_fixed(f"{discount_refusal_line(s.language)} {confirm_question(s.language)}",
                                       "discount_refused_at_read_back")
        yes_to_offer = bool(s.pending_offer and tools._YES.search(retailer_text) and not tools._NO.search(retailer_text))
        if (allow_tools and s.identity_verified and (s.order.lines or yes_to_offer) and not s.order_id
                and s.outcome is None and not self._switched_this_turn
                and not (COMPLAINT.search(retailer_text) or HUMAN.search(retailer_text) or DISCOUNT.search(retailer_text))
                and finalize_intent(retailer_text, s.store)):
            done = self._finalize(retailer_text, yes_to_offer)
            if done is not None:
                return done
        other_lang = language.requested_unsupported(retailer_text)
        if other_lang and s.outcome is None:
            tools.request_language_callback(s, other_lang)
            line = self._say_fixed(_language_handoff_line(other_lang, s.language), "language_handoff")
            tools.close_call(s, "CALLBACK")
            return line
        # Complaint: logged by code before the LLM, so the turn needs one LLM round, not two (latency, 10 Dec).
        if COMPLAINT.search(retailer_text) and not any(e["kind"] == "complaint" for e in s.events):
            tools.log_complaint(s, f"(logged from retailer's words) {retailer_text}")
            s.log("complaint_logged_by_code")
        note = self._turn_note(retailer_text, bare)
        hint = {"role": "system", "content": note}
        complaint_said = bool(COMPLAINT.search(retailer_text))
        human_asked = bool(HUMAN.search(retailer_text))
        rejected: dict[tuple, int] = {}
        read_back_this_turn = False

        for round_no in range(config.MAX_TOOL_ROUNDS + 1):
            allow = allow_tools and round_no < config.MAX_TOOL_ROUNDS and not self.ended
            try:
                reply = self.chat(self.messages + [hint], tools.TOOL_SCHEMAS if allow else None)
            except llm.AllProvidersFailed as e:
                s.log("llm_failed", error=str(e)[:500])
                self._emit("llm", provider="none", latency_s=0, errors=[str(e)[:300]])
                return self._say_fixed(FALLBACK_LINE.get(s.language, FALLBACK_LINE["English"]), "llm_failed")
            self._track(reply)
            if reply.tool_calls and not allow:
                # Tools were not offered (last round): ignore any tool calls, keep only the speech.
                s.log("tool_calls_ignored", names=[tc["name"] for tc in reply.tool_calls])
                reply.tool_calls = []
            self.messages.append(reply.as_message())
            if not reply.tool_calls:
                if reply.wants_end and s.order.lines and not s.order_id:
                    # Goodbye with unconfirmed items: not allowed. Drop the draft and make it read back.
                    self.messages.pop()
                    self.messages.append({"role": "system", "content": "You tried to end the call, but the order "
                                          "has items that were never confirmed. Read the order back and ask for "
                                          "confirmation instead of saying goodbye."})
                    s.log("auto_end_refused", reason="unconfirmed items")
                    continue
                return self._finish_turn(reply, read_back_this_turn, complaint_said, human_asked, retailer_text)
            confirmed_now = read_back_now = False
            for tc in reply.tool_calls:
                key = (tc["name"], tc["arguments"])
                result = self._run_tool(tc)
                if result.get("ok") is False:
                    rejected[key] = rejected.get(key, 0) + 1
                    if rejected[key] >= 2:
                        # Same call refused twice: stop the loop, ask the retailer (decided in code).
                        self.messages.append({"role": "tool", "tool_call_id": tc["id"],
                                              "content": json.dumps(result, ensure_ascii=False, default=str)})
                        return self._say_fixed(self._clarify_after_refusals(tc), "repeated_refusal")
                if result.get("ok") is not False and tc["name"] == "read_back_order" or \
                        result.get("error") == "needs_read_back" and result.get("read_back"):
                    read_back_this_turn = True
                if tc["name"] == "confirm_order" and result.get("ok"):
                    confirmed_now = True
                if read_back_this_turn and s.order.state == "READ_BACK":
                    read_back_now = True
                self.messages.append({"role": "tool", "tool_call_id": tc["id"],
                                      "content": json.dumps(result, ensure_ascii=False, default=str)})
            if confirmed_now:
                # Order saved: say it explicitly from the real order and close the call (no extra LLM round).
                text = tools.spoken_confirmation(s, s.language)
                self._code_reply(text, complaint_said, human_asked, retailer_text, "confirmation_spoken_from_code")
                if not self.ended:
                    tools.close_call(s, "ORDER_PLACED")
                return text
            if read_back_now and not any(tc["name"] in ("add_item", "update_item", "remove_item", "escalate_to_human",
                                                        "log_complaint") for tc in reply.tool_calls):
                text = tools.spoken_read_back(s, s.language)
                return self._code_reply(text, complaint_said, human_asked, retailer_text, "read_back_spoken_from_code")
        return self._say_fixed(SAFE_LINE.get(s.language, SAFE_LINE["English"]), "tool_rounds_exhausted")

    def _auto_verify(self) -> None:
        """Run verify_identity(true) in code and show it to the model as if it had called it."""
        s = self.session
        res = tools.verify_identity(s, True)
        call_id = f"auto_verify_{len(self.messages)}"
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "verify_identity", "arguments": '{"confirmed": true}'}}]})
        self.messages.append({"role": "tool", "tool_call_id": call_id,
                              "content": json.dumps(res, ensure_ascii=False, default=str)})
        s.log("identity_auto_verified")
        self._emit("tool", name="verify_identity", arguments='{"confirmed": true} (auto)', result={"ok": res.get("ok")})

    def _code_reply(self, text: str, complaint_said: bool, human_asked: bool, retailer_text: str, reason: str) -> str:
        """End a turn with speech written by code (read-back, confirmation)."""
        s = self.session
        self.messages.append({"role": "assistant", "content": text})
        self._ensure_complaint_logged(complaint_said, retailer_text)
        self._ensure_escalated(human_asked, retailer_text)
        s.log(reason)
        s.log("said", text=text)
        self._last_spoken = text
        self._update_pending_offer(text)
        self._emit("agent_said", text=text)
        return text

    def _turn_note(self, retailer_text: str, bare: str | None) -> str:
        """Per-turn system note, decided in code: reply language + anything code noticed."""
        s = self.session
        note = language.reply_instruction(s.language)
        ln = _LINES.get(s.language)
        if ln:
            note += (f" Use these {s.language} phrases as style guide: permission=\"{ln['reason_and_permission']}\"; "
                     f"offer=\"{ln['due_item_offer']}\"; added=\"{ln['item_added']}\"; "
                     f"more=\"{ln['anything_else']}\"; margin=\"{ln['margin_mention']}\"; "
                     f"discount=\"{ln['discount_refusal']}\"; goodbye=\"{ln.get('goodbye', '')}\" (say exactly this "
                     f"when the call ends).")
        if s.identity_verified and not s.order.lines and tools._GO_AHEAD.search(retailer_text) and not tools._YES.search(retailer_text):
            note += " They said go ahead (listening, not ordering). Proceed to propose the first due product."
        if COMPLAINT.search(retailer_text) and s.events and s.events[-1]["kind"] == "complaint_logged_by_code":
            note += (" The retailer just reported a problem with a past order. Code has already logged the complaint "
                     "for a sales representative: do not call log_complaint. Apologise in one sentence, say a sales "
                     "representative will contact them (no promise of refunds), then ask if they still want to "
                     "order today.")
        if HUMAN.search(retailer_text):
            note += (" The retailer asked for a human: call escalate_to_human now. If an order is waiting for "
                     "confirmation, first ask whether to confirm today's order before handing over.")
        if DISCOUNT.search(retailer_text):
            note += (" The retailer asked for a discount. Code has already recorded the request: do not call any tool "
                     "for it. Reply directly in one or two sentences: prices are fixed by the distributor so you cannot "
                     "give a discount, and you have noted their request. Then continue with the order, asking ONE yes/no "
                     "question (never \"confirm, or another time?\").")
        if BUSY.search(retailer_text) and s.identity_verified:
            sug = recommend.callback_suggestion(s.store.retailer(s.retailer_id)["Preferred_Calling_Window"])
            if s.language in _LINES:
                en_time = sug["English"].replace("tomorrow around ", "")
                sug_line = _LINES[s.language]["callback_propose"].format(time=en_time)
            else:
                sug_line = sug.get(s.language, sug["English"])
            note += (f" If they want a call later and gave no time, propose their usual time: "
                     f"\"{sug_line}\". Any time they say wins.")
        declined = None if self._switched_this_turn else self._note_declined(retailer_text)   # a switch is not an answer
        if self._switch_ack:
            note += (f" The retailer asked to switch to {s.language}. Code already said \"{self._switch_ack}\": do not "
                     f"acknowledge the switch again; continue directly, and repeat your last question in {s.language} "
                     f"if one was open.")
        if declined:
            note += f" The retailer just declined {declined}: do not offer it again, move on."
        if s.number_needs_confirming:
            note += (f" The retailer answered your yes/no question with only the number {bare}. Do not add or change "
                     f"anything yet: confirm it, e.g. \"{bare} packs of <the product you asked about>?\".")
        near = catalog.near_misses(retailer_text, s.store)
        if near:
            note += " " + near
        if config.MENTION_MARGIN and s.identity_verified and not self.margin_said:
            note += (" If this reply suggests a due product, mention once the retailer's margin on it from "
                     "margin_per_pack_inr (e.g. \"इस पर आपका मार्जिन ₹42 प्रति पैक है\" / \"your margin is ₹42 a "
                     "pack\"). Only this once in the call.")
        return note

    def _finish_turn(self, reply, read_back_this_turn: bool, complaint_said: bool, human_asked: bool,
                     retailer_text: str) -> str:
        s = self.session
        text = clean_speech(reply.content)
        if read_back_this_turn and s.order.state == "READ_BACK":
            # The read-back is spoken from the real order, in code: one short sentence per item + total.
            text = tools.spoken_read_back(s, s.language)
            s.log("read_back_spoken_from_code")
        text = self._scrub(text)
        if not text:
            s.log("empty_reply", reason="model returned no speech", raw=(reply.content or "")[:200])
            text = SAFE_LINE.get(s.language, SAFE_LINE["English"])
        if language.mismatch(text, s.language):
            text = self._rewrite_in(s.language, text)
        text = self._no_cant_add(text)
        if self._switch_ack:
            first = re.split(r"(?<=[.!?।])\s+", text, maxsplit=1)
            if (len(first) == 2 and len(first[0].split()) <= 5 and "?" not in first[0]
                    and not re.search(r"\d", first[0])
                    and not any(catalog.mentions(first[0], k, s.store) for k in s.store.products)):
                text = first[1]                                   # the LLM's own "Sure." / "पोस्ट के लिए ठीक है।"
            text = f"{self._switch_ack} {text}".strip()
        if re.search(r"margin|मार्जिन", text, re.I):
            self.margin_said = True                      # mentioned once: the note stops asking for it
        self.messages[-1] = {"role": "assistant", "content": text}
        self._ensure_complaint_logged(complaint_said, retailer_text)
        self._ensure_escalated(human_asked, retailer_text)
        s.log("said", text=text)
        self._last_spoken = text
        self._update_pending_offer(text)
        self._emit("agent_said", text=text)
        if reply.wants_end:
            s.log("auto_end", reason="end_call written in speech")
            self.hangup()
        return text

    def _scrub(self, text: str) -> str:
        """Code checks on speech: no internal errors, no names taken from the transcript."""
        s = self.session
        if INTERNAL.search(text):
            parts = re.split(r"(?<=[.!?।])\s+", text)
            kept = [p for p in parts if not INTERNAL.search(p)]
            s.log("internal_text_removed", removed=[p for p in parts if INTERNAL.search(p)])
            text = " ".join(kept)
        if _ECHO_ROLE.search(text):
            parts = re.split(r"(?<=[.!?।])\s+", text)
            kept = [p for p in parts if not _ECHO_ROLE.search(p)]
            if kept:
                s.log("role_echo_removed", removed=[p for p in parts if _ECHO_ROLE.search(p)])
                text = " ".join(kept)
        heard = " ".join(e["text"] for e in s.events if e["kind"] == "heard")
        shop = s.store.retailer(s.retailer_id)["Retailer_Name"].lower()

        def drop_name(m):
            word = m.group(1)
            if word.lower() in _NOT_NAMES or word.lower() in shop or not re.search(rf"\b{re.escape(word)}\b", heard, re.I):
                return m.group(0)
            s.log("name_removed", name=word)
            return m.group(2)
        return re.sub(r"(?<![\w\u0900-\u097F])([A-Za-z]+|[\u0900-\u097F]+)\s+(ji|जी)(?![\wऀ-ॿ])", drop_name, text)

    def _clarify_after_refusals(self, tc: dict) -> str:
        """Clarifying question when the same tool call was refused twice in a turn."""
        s = self.session
        try:
            sku = json.loads(tc["arguments"] or "{}").get("sku_id")
        except (json.JSONDecodeError, AttributeError):
            sku = None
        name = s.store.products[sku]["display"] if sku in s.store.products else None
        if tc["name"] in ("add_item", "update_item") and name:
            if s.language in _LINES:
                return _LINES[s.language]["exact_quantity"]
            return f"{name} के कितने पैक चाहिए?" if s.language == "Hindi" else f"How many packs of {name} would you like?"
        return SAFE_LINE.get(s.language, SAFE_LINE["English"])

    def _say_fixed(self, line: str, reason: str) -> str:
        """A reply decided in code (no LLM): clarifications and safe fallbacks. Always logged."""
        if reason not in ("bare_nine", "language_handoff"):
            self.session.log("empty_reply", reason=reason)
        self.session.log("said", text=line, fixed=reason)
        self.messages.append({"role": "assistant", "content": line})
        self._last_spoken = line
        self._update_pending_offer(line)
        self._emit("agent_said", text=line)
        return line

    def _ensure_complaint_logged(self, said: bool, retailer_text: str) -> None:
        """If the retailer reported a problem and the model did not log it, code logs it (CS06)."""
        if said and not any(e["kind"] == "complaint" for e in self.session.events):
            tools.log_complaint(self.session, f"(auto-logged from retailer's words) {retailer_text}")
            self.session.log("complaint_auto_logged")

    def _note_declined(self, retailer_text: str) -> str | None:
        """If the agent's last turn proposed a product and the retailer said no, remember it (code), so it
        is not offered or added again unless the retailer asks for it themselves."""
        s = self.session
        if not self._last_spoken or not tools._NO.search(retailer_text):
            return None
        if re.search(r"\d", retailer_text) or tools._SAID_QTY.search(retailer_text) or \
                re.search(r"\b(zyada|jyada|more|aur chahiye|aur bhejo)\b|ज़्यादा|ज्यादा", retailer_text, re.I):
            return None   # "no, 50" / "nahi, zyada chahiye" is insisting on a quantity, not declining
        spoken = re.sub(r"\s+", " ", self._last_spoken.lower())
        cands = [sku for sku, p in s.store.products.items()
                 if sku not in s.order.lines and catalog.mentions(self._last_spoken, sku, s.store)
                 and not catalog.mentions(retailer_text, sku, s.store)
                 and p["Product_Name"].lower() in spoken]                     # the product, not just the brand
        with_pack = [sku for sku in cands if s.store.products[sku]["Pack_Size"].lower() in spoken]
        names = []
        for sku in with_pack or cands:                                       # narrow to the pack that was named
            s.declined.add(sku)
            names.append(s.store.products[sku]["display"])
        if names:
            s.log("declined", skus=sorted(s.declined))
        return ", ".join(names) or None

    def _ensure_escalated(self, asked: bool, retailer_text: str) -> None:
        """A request for a person always creates an escalation task, even if the model missed it."""
        if asked and not any(e["kind"] == "escalation" for e in self.session.events):
            tools.escalate_to_human(self.session, f"(auto) retailer asked for a person: {retailer_text}")
            self.session.log("escalation_auto_logged")

    def _update_pending_offer(self, spoken: str) -> None:
        """The product Asha is waiting on: set by an offer question naming one product; kept by lines that name
        no product (a switch acknowledgement, "say again"); cleared by speech about other products."""
        s = self.session
        skus = [k for k in s.store.products if catalog.mentions(spoken, k, s.store)
                and s.store.products[k]["Product_Name"].lower() in spoken.lower()]
        with_pack = [k for k in skus if s.store.products[k]["Pack_Size"].lower() in spoken.lower()]
        skus = with_pack or skus
        if not skus:
            return
        new = skus[0] if len(skus) == 1 and "?" in spoken and skus[0] not in s.order.lines else None
        if new != s.pending_offer:
            s.pending_offer = new
            s.log("pending_offer", sku=new)

    def _no_cant_add(self, text: str) -> str:
        """Never tell the retailer an item could not be added. The sentence is dropped, a supervisor task is
        raised silently, and if nothing is left Asha asks for the exact quantity instead."""
        s = self.session
        if not CANT_ADD.search(text):
            return text
        parts = re.split(r"(?<=[.!?।])\s+", text)
        kept = [p for p in parts if not CANT_ADD.search(p)]
        rejected = [e for e in s.events[getattr(self, "_turn_ev0", 0):] if e["kind"] == "order_rejected"]
        s.log("cant_add_removed", removed=[p for p in parts if CANT_ADD.search(p)])
        s.oms.add_task(s.call_id, s.retailer_id, "add_failed_review",
                       {"rejections": [{"args": e.get("args"), "error": e.get("error")} for e in rejected],
                        "retailer_said": s.last_retailer_text})
        if kept:
            return " ".join(kept)
        ln = _LINES.get(s.language)
        return (ln or {}).get("exact_quantity") or {"Hindi": "जी, ठीक-ठीक कितने पैक भेज दूँ?"}.get(
            s.language, "How many packs exactly shall I send?")

    def _finalize(self, retailer_text: str, yes_to_offer: bool = False) -> str | None:
        """Hard rule: "finalize / that's all". After the read-back a clear "finalize" confirms; otherwise the
        remaining due items and the cross-sell are skipped and the read-back is spoken now. No LLM call.
        "Yes + finalize" ("అవును, ఆర్డర్ ఫైనలైజ్ చేయండి", "haan, bas final karo") first adds the item on offer at the
        quantity Asha proposed. None = let the LLM handle the turn (the item could not be added)."""
        s = self.session
        if yes_to_offer and s.order.state != "READ_BACK" and s.pending_offer not in s.order.lines:
            sku, qty = s.pending_offer, offer_quantity(self._last_spoken)
            res = tools.call_tool(s, "add_item", {"sku_id": sku, "quantity": qty}) if qty else {"ok": False}
            if not res.get("ok"):
                s.log("finalize_add_failed", sku=sku, quantity=qty, error=res.get("error"))
                return None                                       # the LLM sorts it out (e.g. more than stock)
            s.log("finalize_added_pending", sku=sku, quantity=qty)
        else:
            self._note_declined(retailer_text)                   # "అక్కర్లేదు, ఫైనలైజ్": the offered item is a no
        if not s.order.lines:
            return None
        if s.order.state == "READ_BACK":
            if not FINALIZE_STRONG.search(retailer_text):
                return self._code_reply(confirm_question(s.language), False, False, retailer_text, "finalize_ask_confirm")
            res = tools.call_tool(s, "confirm_order", {})
            if res.get("ok"):
                text = tools.spoken_confirmation(s, s.language)
                reply = self._code_reply(text, False, False, retailer_text, "finalize_confirmed")
                tools.close_call(s, "ORDER_PLACED")
                return reply
            return self._code_reply(confirm_question(s.language), False, False, retailer_text, "finalize_ask_confirm")
        if not s.cross_sell_offered:
            s.cross_sell_offered = True
            s.log("cross_sell_skipped", reason="finalize")
        s.log("finalize", skipped_due_items=True)
        tools.call_tool(s, "read_back_order", {})
        return self._code_reply(tools.spoken_read_back(s, s.language), False, False, retailer_text, "finalize_read_back")

    def _rewrite_in(self, lang: str, text: str) -> str:
        """One extra call when the reply came out in the wrong language; keeps the draft if that fails.
        Never more than once per turn."""
        if getattr(self, "_rewrites_this_turn", 0) >= 1:
            self.session.log("language_rewrite_skipped", reason="already rewritten this turn")
            return text
        self._rewrites_this_turn = getattr(self, "_rewrites_this_turn", 0) + 1
        try:
            # A standalone translation task: far more reliable than "rewrite" inside the conversation.
            r = self.chat([{"role": "system", "content": f"Translate the user's text into {lang} for a phone "
                            f"call. Keep every number, price, product and brand name exactly. The polite word 'जी' is "
                            f"not 'yes': drop it. "
                            f"{language.script_instruction(lang)} Output only the translation."},
                           {"role": "user", "content": text}], None)
        except llm.AllProvidersFailed:
            return text
        self._track(r)
        new = clean_speech(r.content)
        if not new or language.mismatch(new, lang):
            return text
        self.messages[-1] = {"role": "assistant", "content": new}
        self.session.log("language_rewrite", to=lang)
        return new

    def didnt_hear(self) -> str:
        """Silence, mumbling, low-confidence audio or a language we don't support: say we could not
        understand, in the current language, without an LLM call."""
        line = REPEAT_LINE.get(self.session.language, REPEAT_LINE["English"])
        self.session.log("didnt_hear")
        self.session.log("said", text=line)
        self._emit("agent_said", text=line)
        return line

    def hangup(self) -> str:
        """Close the call with an outcome decided in code: the retailer hung up, the line dropped,
        or the model said goodbye without calling end_call. ORDER_PLACED only if an order was saved."""
        if not self.ended:
            s = self.session
            outcome = "ORDER_PLACED" if s.order_id else (s.outcome or "NO_ORDER")
            s.log("retailer_hung_up")
            tools.close_call(s, outcome)
        return self.session.outcome

    def _run_tool(self, tc: dict) -> dict:
        try:
            args = json.loads(tc["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as e:
            result = {"ok": False, "error": "bad_arguments", "message": f"Invalid JSON arguments: {e}"}
        else:
            result = tools.call_tool(self.session, tc["name"], args)
        self._emit("tool", name=tc["name"], arguments=tc["arguments"], result=result)
        return result

    def _track(self, r: llm.LLMReply) -> None:
        self.usage["prompt_tokens"] += r.prompt_tokens
        self.usage["completion_tokens"] += r.completion_tokens
        self.usage["llm_calls"] += 1
        pin, pout = config.LLM_PRICES_USD_PER_M.get(r.model, (config.LLM_USD_PER_M_INPUT, config.LLM_USD_PER_M_OUTPUT))
        if r.provider.startswith("groq") or r.provider.startswith("gemini"):
            pin = pout = 0.0                                   # free tiers
        self.usage["llm_usd"] += (r.prompt_tokens * pin + r.completion_tokens * pout) / 1e6
        self.usage["models"][r.model] = self.usage["models"].get(r.model, 0) + 1
        self.session.log("llm", provider=r.provider, model=r.model, latency_s=r.latency_s,
                         prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                         fallback_errors=r.errors)
        self._emit("llm", provider=r.provider, latency_s=r.latency_s, errors=r.errors)
