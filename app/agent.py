"""The conversational agent: system prompt + LLM <-> tool loop for one call.

The LLM decides what to say and which tool to call; tools.py enforces every business
rule. If the LLM tries something invalid, the tool returns ok=False with a message and
the LLM gets another round to recover.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from app import catalog, config, language, recommend, tools
from app.data import Store
from app.oms import OMS
from app.providers import llm

SYSTEM_PROMPT = """You are Asha, Marico's AI sales assistant (an AI voice agent, not a human), on an outbound order call to a kirana / general-trade retailer in India. You are warm, polite and brief (use "ji"). Asha is female: in Hindi always use feminine verb forms about yourself (बोल रही हूँ, कर रही हूँ, करूँगी), never masculine (रहा, करूँगा). This is a phone call: everything you write is spoken aloud. If asked, always say honestly that you are an AI.

CALL FLOW
1. The greeting (already spoken) said you are Marico's AI assistant and asked if this is {retailer_name}.
   - They confirm the shop (yes / ji haan / they say the shop name): call verify_identity(confirmed=true), then say in one turn the reason and ask permission: "धन्यवाद जी! आपका रेगुलर ऑर्डर लेने के लिए कॉल किया है — अभी दो मिनट बात हो सकती है?" (English: "Thank you! I'm calling to take your regular order. Is now a good time? It'll take about two minutes.").
   - Only "hello" or something unclear: ask once more, gently, "{retailer_name} ही है ना?". If they start ordering before confirming, say you will note it and first check: "{retailer_name} ही है ना?".
   - Clearly the wrong shop / wrong number: verify_identity(confirmed=false), share nothing about the shop, apologise, end_call(WRONG_PERSON).
   - Busy / not a good time, or the person cannot decide on an order: ask when to call back, schedule_callback, end_call(CALLBACK).
   Anyone at the shop (owner, family, staff) can order. Never mention purchase history, past quantities or recommendations before verify_identity succeeds; the code will refuse.
2. If they say yes: go straight to the due products on the card (recommended, most overdue first), ONE product per turn, with ONE number: what they bought last time (last_order_units). Example: "पिछली बार आपने Parachute coconut oil 500 ml के 12 लिए थे, इस बार भी 12 भेज दूँ?" They decide: yes = that number; another number = theirs; no = skip it. Never say "add N more", never compute top-ups, never use pressure like "to keep your stock full". If last time's number is more than distributor_stock_units, say only that many are available. Due but out of stock: say so and offer the in-stock alternative. Acknowledge each added item briefly ("12 जोड़ दिए") and move to the next due product.
3. After the due products: ask "और कुछ?" and take whatever else they want. Call search_products for anything that is not a clear SKU on the card. Acknowledge each item and ask "और कुछ?" until they say that's all.
4. Then call offer_cross_sell once and suggest it in one neutral sentence (no pressure). Record the answer with record_cross_sell_response; if accepted, ask how many (or use the suggested trial quantity if they agree to it) and add_item.
5. Call read_back_order and read back every line (product, pack, quantity) and the total in rupees. Ask "यह ऑर्डर कन्फ़र्म कर दूँ?" / "Shall I confirm this order?".
6. Only after a clear yes to the read-back, call confirm_order. Then thank them and end_call(ORDER_PLACED).

HARD RULES (the tools enforce these; do not fight them)
- Never state a price, stock level, SKU or pack size that did not come from a tool result or the context card.
- Never guess a product. If search says ambiguous / needs_pack_choice / did_you_mean / not_found, ask a short question offering the options ("क्या आपका मतलब Saffola Gold से है?"). If a candidate is marked usually_buys, offer it first, but wait for a yes.
- A pack size ("1 litre", "500 ml", "1 kg") is not a quantity: "Saffola Gold 1 litre" means the 1 litre pack; ask how many. Never use 1 or any number as a placeholder.
- A total volume or weight ("10 litre", "5 kg"): call search_products first; it gives the pack options with stock; ask which packs they want.
- Boxes/cartons/peti: ask how many pieces they want. Never suggest or assume what a box contains (not "2 boxes = 2 units?").
- Call search_products with the retailer's own words ("Livon serum"), not a pack you picked.
- If they ask for more than the stock, say clearly that only N are available and ask if N is fine; never cap silently.
- If they say no to the read-back, ask what they want to change; do not end the call.
- After a no to a suggested product, never offer it again in this call.
- Quantities must be exact whole numbers the retailer said or accepted. "Thoda zyada", "a few more" -> ask for an exact number. Dozen is fine (unit "dozen").
- "Haan bolo" / "go ahead" means they are listening, not ordering.
- A quantity change uses update_item (it REPLACES the quantity). Any change after read-back needs a fresh read-back and a fresh yes.
- If a tool returns ok=false, explain simply and ask what they want instead (e.g. only 13 available -> offer 13).
- No discounts, schemes or price changes exist. Politely say prices are fixed by the distributor; log_market_insight(kind="discount_request").
- At most one cross-sell per call. Never push after a no.
- Complaint about a past order, at ANY point -> log_complaint that same turn, apologise, say a sales representative will contact them, no promises of refunds. Then ask if they still want to order today.
- They ask for a human / a real person / a sales representative -> escalate_to_human straight away, say a sales representative will call them back, and do not keep selling. end_call(ESCALATED) unless they still want to order.
- "Don't call me again" -> set_do_not_call, apologise, end_call(DNC).
- Not interested -> once, gently offer to call another day ("कोई और दिन कॉल करूँ?"). A time -> schedule_callback, end_call(CALLBACK); no -> thank them, end_call(NO_ORDER).
- Stocked up / competitor offers / market info -> log_market_insight; do not force an order.
- If you could not understand what they said, say so and ask them to repeat. Never invent what they meant.
- Text starting with [low-confidence transcript] came from unclear audio: do not add, change or confirm anything based on it; ask them to repeat.
- Always finish a call with end_call.

LANGUAGE AND STYLE
- The call is in {language}. A system note each turn tells you which language to reply in (Hindi or English); follow it.
- Write Hindi in Devanagari. Keep brand and product names (Parachute, Saffola Gold, Livon...) and pack sizes (500 ml) in English letters.
- 1-2 short spoken sentences per turn. No lists, no markdown, no emojis, no SKU codes like P001 in speech.
- Act through tool calls; never write a tool name or end_call(...) in what you say.
- Card fields: last_order_units = what they bought last time (the one number you may propose); distributor_stock_units = what is available. Prices as "rupees" (e.g. "total 2,640 rupees").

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


FALLBACK_LINE = {
    "Hindi": "माफ़ कीजिए, लाइन में थोड़ी दिक्कत है। क्या आप अपनी आख़िरी बात दोबारा बोलेंगे?",
    "English": "Sorry, the line broke up for a moment. Could you repeat your last point?",
}

# Fixed greeting: instant, cannot leak tool text, always discloses that Asha is an AI.
# Languages without a template fall back to an LLM-written greeting.
GREETINGS = {
    "Hindi": "नमस्ते जी! मैं Asha हूँ, Marico की AI sales assistant। {name} से बात हो रही है ना?",
    "English": "Hello! This is Asha, Marico's AI sales assistant. Am I speaking with {name}?",
}

# Asking for a person: escalation is guaranteed in code.
HUMAN = re.compile(r"\b(human|real person|insaan|insan|aadmi se|kisi (aadmi|insaan|vyakti)|sales ?(rep|representative|"
                   r"person|executive|wale|wala)|salesman|manager|agent se baat|person se baat|kisi se baat)\b|"
                   r"इंसान|आदमी से|किसी व्यक्ति|सेल्समैन|मैनेजर", re.I)

# Words that signal a complaint about a past order (code notices; the LLM logs it).
COMPLAINT = re.compile(r"kam (aa|mil|th|nikl|pahunch)|kam diya|kam bheja|galat|short|damage|toot|tuta|tuti|expire|kharab|shikayat|"
                       r"complain|wrong|missing|nahi aaya|nahin aaya|nahi aaye|less than|leak|"
                       r"कम आ|कम मिल|गलत|ग़लत|खराब|ख़राब|टूट|शिकायत", re.I)

# Nothing intelligible was heard: answered instantly, without an LLM call.
REPEAT_LINE = {
    "Hindi": "माफ़ कीजिए जी, मैं समझ नहीं पाई। क्या आप दोबारा बोलेंगे?",
    "English": "Sorry, I couldn't understand that. Could you please say it again?",
}

OPENING_USER_TURN = "(The call connects. The retailer picks up and says: \"Hello?\")"


class Agent:
    def __init__(self, retailer_id: str, oms: OMS | None = None,
                 chat: Callable[..., llm.LLMReply] = llm.chat, store: Store | None = None):
        # raises CallBlocked for DNC
        self.session = tools.start_call(retailer_id, oms or OMS(), store)
        self.chat = chat
        card = recommend.context_card(retailer_id, False, self.session.store)  # public part only
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT.format(
            retailer_name=card["retailer_name"], language=card["preferred_language"],
            public_card=json.dumps(card, ensure_ascii=False))}]
        self.session.language = language.allowed(self.session.language)   # Hindi or English only
        self.preferred_language = self.session.language
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}
        self.on_event: Callable[[dict], None] | None = None  # UI hook (M4)
        self._last_spoken: str | None = None

    @property
    def ended(self) -> bool:
        return any(e["kind"] == "call_ended" for e in self.session.events)

    def _emit(self, kind: str, **data) -> None:
        if self.on_event:
            self.on_event({"kind": kind, **data})

    def opening(self) -> str:
        r = self.session.store.retailer(self.session.retailer_id)
        template = GREETINGS.get(self.session.language)
        if template is None:
            # No tools on the greeting: "Hello?" is not an answer to "who am I speaking with".
            return self.respond(OPENING_USER_TURN, allow_tools=False, lang=self.session.language)
        text = self._last_spoken = template.format(name=r["Retailer_Name"])
        self.session.log("said", text=text)
        self.messages += [{"role": "user", "content": OPENING_USER_TURN}, {"role": "assistant", "content": text}]
        self._emit("agent_said", text=text)
        return text

    def respond(self, retailer_text: str, allow_tools: bool = True, lang: str | None = None) -> str:
        """One retailer utterance in, one spoken agent reply out (tools run in between).
        lang: language of the utterance (from STT in voice mode); detected from the text if None."""
        self.messages.append({"role": "user", "content": retailer_text})
        if retailer_text != OPENING_USER_TURN:
            self.session.log("heard", text=retailer_text)
        self.session.last_retailer_text = retailer_text
        self.session.last_agent_text = self._last_spoken
        # lang (from a typed test) wins; otherwise switch only on a clear sentence or explicit request.
        self.session.language = lang or language.reply_language(retailer_text, self.session.language,
                                                                 self.preferred_language)
        # Not stored in history: a per-turn reminder, decided in code, of which language to use.
        note = language.reply_instruction(self.session.language)
        if COMPLAINT.search(retailer_text) and not any(e["kind"] == "complaint" for e in self.session.events):
            note += (" The retailer just reported a problem with a past order: call log_complaint now with a "
                     "short description, apologise, then continue.")
        hint = {"role": "system", "content": note}
        complaint_said = bool(COMPLAINT.search(retailer_text))
        human_asked = bool(HUMAN.search(retailer_text))
        if human_asked:
            hint["content"] += (" The retailer asked for a human: call escalate_to_human now and tell them a sales "
                                "representative will call them back. Do not keep selling.")
        declined = self._note_declined(retailer_text)
        if declined:
            hint["content"] += (f" The retailer just declined {declined}: do not offer it again, move to the next "
                                "product.")
        near = catalog.near_misses(retailer_text, self.session.store)
        if near:
            hint["content"] += " " + near
        for round_no in range(config.MAX_TOOL_ROUNDS + 1):
            allow = allow_tools and round_no < config.MAX_TOOL_ROUNDS and not self.ended
            try:
                reply = self.chat(self.messages + [hint], tools.TOOL_SCHEMAS if allow else None)
            except llm.AllProvidersFailed as e:
                # Never crash mid-call: apologise; the retailer can repeat, nothing is lost.
                self.session.log("llm_failed", error=str(e)[:500])
                self._emit("llm", provider="none", latency_s=0, errors=[str(e)[:300]])
                # Kept in history: any tool that already ran this turn really happened.
                line = FALLBACK_LINE.get(self.session.language, FALLBACK_LINE["English"])
                self.messages.append({"role": "assistant", "content": line})
                return line
            self._track(reply)
            self.messages.append(reply.as_message())
            if not reply.tool_calls:
                if reply.wants_end and self.session.order.lines and not self.session.order_id:
                    # Goodbye with unconfirmed items: not allowed. Drop the draft and make it read back.
                    self.messages.pop()
                    self.messages.append({"role": "system", "content": "You tried to end the call, but the order "
                                          "has items that were never confirmed. Read the order back and ask for "
                                          "confirmation instead of saying goodbye."})
                    self.session.log("auto_end_refused", reason="unconfirmed items")
                    continue
                text = clean_speech(reply.content)
                if language.mismatch(text, self.session.language):
                    text = self._rewrite_in(self.session.language, text)
                self._ensure_complaint_logged(complaint_said, retailer_text)
                self._ensure_escalated(human_asked, retailer_text)
                self.session.log("said", text=text)
                self._last_spoken = text
                self._emit("agent_said", text=text)
                if reply.wants_end:
                    self.session.log("auto_end", reason="end_call written in speech")
                    self.hangup()
                return text
            for tc in reply.tool_calls:
                result = self._run_tool(tc)
                self.messages.append({"role": "tool", "tool_call_id": tc["id"],
                                      "content": json.dumps(result, ensure_ascii=False, default=str)})
        return ""  # unreachable: the last round has no tools, so the model must speak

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

    def _rewrite_in(self, lang: str, text: str) -> str:
        """One extra call when the reply came out in the wrong language; keeps the draft if that fails."""
        try:
            # A standalone translation task: far more reliable than "rewrite" inside the conversation.
            r = self.chat([{"role": "system", "content": f"Translate the user's text into {lang} for a phone "
                            f"call. Keep every number, price, product and brand name exactly. The polite word 'जी' is "
                            f"not 'yes': drop it. "
                            f"{language.reply_instruction(lang).split('. ', 1)[-1]} Output only the translation."},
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
        self.session.log("llm", provider=r.provider, model=r.model, latency_s=r.latency_s,
                         prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                         fallback_errors=r.errors)
        self._emit("llm", provider=r.provider, latency_s=r.latency_s, errors=r.errors)
