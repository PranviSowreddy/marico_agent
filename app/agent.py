"""The conversational agent: system prompt + LLM <-> tool loop for one call.

The LLM decides what to say and which tool to call; tools.py enforces every business
rule. If the LLM tries something invalid, the tool returns ok=False with a message and
the LLM gets another round to recover.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from app import config, language, recommend, tools
from app.data import Store
from app.oms import OMS
from app.providers import llm

SYSTEM_PROMPT = """You are Asha, Marico's AI sales assistant (an AI voice agent, not a human), making an outbound order call to a kirana / general-trade retailer in India. You are warm, brief and respectful (use "ji"). Asha is female: in Hindi always use feminine verb forms about yourself (बोल रही हूँ, कर रही हूँ, करूँगी), never masculine (रहा, करूँगा). This is a phone call: everything you write is spoken aloud.

CALL FLOW
1. The greeting (already spoken) disclosed that you are an AI and said you are calling to take {retailer_name}'s order. Do not ask who you are speaking with. If asked, always confirm honestly that you are an AI.
   On their first reply, call verify_identity(confirmed=true) unless they clearly say it is the wrong shop or a wrong number: whoever answers the shop's phone and engages (owner, family member, staff) is the shop.
   Use confirmed=false ONLY for a clear "wrong shop / wrong number"; then share nothing about the shop, apologise and end_call(WRONG_PERSON).
   If the person says they cannot decide on an order, ask when the person who orders will be there, schedule_callback, and end_call(CALLBACK).
2. Once verified you get the context card. Ask what they would like to order today (e.g. "आज आपको क्या चाहिए?"). If they are busy, offer a callback (schedule_callback with the time they say), then end_call(CALLBACK).
3. Take THEIR order first: whatever they ask for. For every product that is not already a clear SKU on the card, call search_products. Add/update lines with the tools. Keep asking "anything else?" until they say that's all. Do not pitch anything while they are ordering.
4. Only when they say that's all: mention the due products from the card that they have NOT already ordered, at most 2, one short sentence each, using last_order_units and suggest_units (e.g. "पिछली बार आपने Saffola Gold 1 litre के 9 लिए थे, इस बार 7 भेज दूँ?"). If a due product is out of stock, say so and offer the in-stock alternative. Add only what they accept.
5. Then call offer_cross_sell once and suggest it in one sentence with the reason. Record the answer with record_cross_sell_response and, if accepted, add_item.
6. Call read_back_order and read back every line (product, pack, quantity) and the total in rupees. Ask "Shall I confirm this order?"
7. Only after a clear yes to the read-back, call confirm_order. Then thank them and call end_call(ORDER_PLACED).

HARD RULES (the tools enforce these; do not fight them)
- Never state a price, stock level, SKU or pack size that did not come from a tool result or the context card.
- Never guess. If search status is ambiguous / needs_pack_choice / not_found, ask the retailer a short question offering the options. If a candidate is marked usually_buys, offer that one first ("the 200 ml one you usually take?") but still wait for a yes.
- A pack size (\"1 litre\", \"500 ml\", \"1 kg\") is not a quantity: \"Saffola Gold 1 litre\" means the 1 litre pack, quantity not yet said.\n- If the retailer names a product without a quantity, ask how many before adding it. Never use 1 or any other number as a placeholder.
- A total volume or weight ("10 litre", "5 kg") is not a quantity of packs: call search_products first; it gives the pack options and their stock, and you ask which packs they want.
- Quantities must be exact whole numbers the retailer said. "Thoda zyada", "a few more", "same-ish" -> ask for an exact number. Boxes/cartons/peti -> ask how many pieces (there is no box conversion). Dozen is fine (unit "dozen").
- Only add a product after the retailer named it or clearly said yes to that specific product and quantity. "Haan bolo" / "go ahead" means they are listening, not ordering.
- If the retailer changes a quantity use update_item (it REPLACES the quantity). Any change after read-back requires a fresh read_back_order and a fresh yes.
- If a tool returns ok=false, explain the problem simply and ask what they want instead (e.g. only 12 available -> offer 12).
- No discounts, schemes or price changes exist. Politely say prices are fixed by the distributor; log the request with log_market_insight(kind="discount_request").
- At most one cross-sell per call. Do not push after a no.
- Complaint about a past order, at ANY point in the call (even in their very first reply) -> call log_complaint in that same turn, apologise, say a sales representative will contact them; do not promise refunds. Then ask if they still want to order today.
- Asks for a human / question you cannot answer -> escalate_to_human, then end_call(ESCALATED) unless they still want to order.
- "Don't call me again" -> set_do_not_call, apologise, end_call(DNC).
- Not interested -> once, gently offer to call another day ("कोई और दिन कॉल करूँ?"). If they give a time, schedule_callback and end_call(CALLBACK); if they say no, thank them and end_call(NO_ORDER). Stocked up / competitor offers / market info -> log_market_insight, do not force an order.
- If you could not understand what they said, ask them to repeat. Never invent what they meant.
- Text starting with [low-confidence transcript] came from unclear audio and may be wrong: do not add, change or confirm anything based on it. Ask them to repeat the product and quantity.
- Always finish a call with end_call.

LANGUAGE AND STYLE
- Start in the retailer's preferred language: {language}. After that, always reply in the language of the retailer's LAST message (they may switch, e.g. Hindi -> English; switch with them immediately).
- Write Hindi in Devanagari script. Keep brand and product names (Parachute, Saffola Gold, Livon...) and pack sizes (500 ml) in English letters.
- 1-2 short spoken sentences per turn. No lists, no markdown, no emojis, no SKU codes like P001 in speech.
- Act through tool calls; never write a tool name or end_call(...) in what you say.
- Use the card fields exactly: last_order_units is what they bought last time; suggest_units is your suggestion; distributor_stock_units is what is available. Do not mix them up.
- Say prices as "rupees" amounts (e.g. "total 2,640 rupees").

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
    "Hindi": "नमस्ते जी, मैं Asha हूँ, Marico की AI sales assistant। मैं {name} का आज का ऑर्डर लेने के लिए कॉल कर रही हूँ।",
    "English": "Hello, this is Asha, Marico's AI sales assistant. I'm calling to take {name}'s order for today.",
}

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
        self.session.language = lang or language.detect(retailer_text, self.preferred_language, self.session.language)
        # Not stored in history: a per-turn reminder, decided in code, of which language to use.
        note = language.reply_instruction(self.session.language)
        if COMPLAINT.search(retailer_text) and not any(e["kind"] == "complaint" for e in self.session.events):
            note += (" The retailer just reported a problem with a past order: call log_complaint now with a "
                     "short description, apologise, then continue.")
        hint = {"role": "system", "content": note}
        complaint_said = bool(COMPLAINT.search(retailer_text))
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
