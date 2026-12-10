"""The tools the LLM may call, and the CallSession that holds one call's state.

Every tool returns a dict with "ok". On a rule violation it returns ok=False with an
"error" code and a "message" telling the LLM what to say/ask - it never raises to the LLM.
There is deliberately NO discount tool: discount requests can only be declined and logged.
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

from app import catalog, config, language, recommend
from app.data import Store, get_store
from app.oms import OMS
from app.order import Order, OrderError

OUTCOMES = {"ORDER_PLACED", "NO_ORDER", "CALLBACK", "ESCALATED", "DNC", "WRONG_PERSON", "DECLINED", "DECLINED_PRICE"}


class CallBlocked(Exception):
    """Raised by start_call when the retailer must not be called (e.g. Do-Not-Call)."""


@dataclass
class CallSession:
    retailer_id: str
    oms: OMS
    store: Store = field(default_factory=get_store)
    call_id: str = field(default_factory=lambda: f"CALL-{uuid.uuid4().hex[:8]}")
    identity_verified: bool = False
    identity_checked: bool = False
    cross_sell_offered: bool = False
    cross_sell: dict | None = None
    order_id: str | None = None
    outcome: str | None = None
    language: str | None = None
    events: list[dict] = field(default_factory=list)
    # Set by the agent each turn so add_item can check the retailer actually asked (None = no check).
    last_retailer_text: str | None = None
    last_agent_text: str | None = None
    lost_demand_logged: set = field(default_factory=set)
    declined: set = field(default_factory=set)       # SKUs the retailer said no to after a suggestion
    pending_offer: str | None = None                 # the product Asha last offered and is waiting on (survives a language switch)
    number_needs_confirming: str | None = None
    cross_sell_offered_at: str | None = None
    started_at: float = field(default_factory=time.time)         # bare number to a yes/no question: confirm before adding

    def __post_init__(self):
        self.order = Order(self.retailer_id, self.store)
        self.language = self.store.retailer(self.retailer_id)["Preferred_Language"]

    def log(self, kind: str, **data) -> None:
        self.events.append({"kind": kind, **data})


def start_call(retailer_id: str, oms: OMS, store: Store | None = None) -> CallSession:
    store = store or get_store()
    r = store.retailer(retailer_id)
    if r["Do_Not_Call"]:
        raise CallBlocked(f"{retailer_id} ({r['Retailer_Name']}) has a Do-Not-Call flag. Call not placed.")
    s = CallSession(retailer_id, oms, store)
    s.log("call_started", retailer_id=retailer_id)
    return s


# ----------------------------------------------------------------------------- tools
def _need_identity(s: CallSession) -> dict | None:
    if not s.identity_verified:
        return {"ok": False, "error": "identity_not_verified",
                "message": "Confirm you are speaking to the retailer before discussing orders or history."}
    return None


# Phrases that clearly say "this is not the retailer / owner" (Hinglish, Devanagari, English).
NOT_RETAILER = re.compile(
    r"wrong number|galat number|galat no|not the owner|not (him|her|them)|no,? this is|this is not|isn'?t|"
    r"owner (nahi|nahin|nhi)|malik (nahi|nahin|nhi)|maalik (nahi|nahin|nhi)|(nahi|nahin) hain?\b.*(owner|malik|maalik)|"
    r"(papa|bhai|bhaiya|beta|chacha|mummy|didi|wife|husband|son|father|brother)\b|"
    r"yeh .*nahi|ye .*nahi|nahi,? yeh|koi aur dukan|dusri dukan|not here|out of (the )?shop|bahar gaye|"
    r"गलत नंबर|ग़लत नंबर|मालिक नहीं|नहीं हैं|यह .*नहीं|पापा|भाई|बेटा", re.I)


_WB_L = r"(?<![A-Za-z0-9_'\u0900-\u0D7F])"     # word boundaries that work in every Indic script
_WB_R = r"(?![A-Za-z0-9_'\u0900-\u0D7F])"
_BUNDLES = language.bundles()          # every language with a line file


def _words(key: str, skip: tuple = ()) -> str:
    ws = {w for b in _BUNDLES.values() for w in b.get(key, []) if w.lower() not in skip and language.safe_word(w)}
    return "|".join(re.escape(w) for w in sorted(ws, key=len, reverse=True)) or "(?!x)x"


_MR_YES_EXTRA = _words("yes_words", skip=("ho", "हो", "हां"))   # (all files; name kept)
_TE_YES_EXTRA = "(?!x)x"
_TE_GO_AHEAD = _words("go_ahead_words_for_shop_check_and_permission_only")
# Tamil இல்ல / "illa" also means "or" ("500 ml illa 1 litre"; tamil_lines.json no_word_caution): it counts as
# "no" only as the whole reply or at the start of a short reply (Kannada/Malayalam "illa" = no works the same way).
# Hindi "na" / "ना" is also a softener ("Hindi mein bolo na", "bhej do na"; R034 call, 10 Dec: "bolo na" was taken
# as a "no" to the product on offer and the confirmed item was lost). Like Tamil இல்ல, it is "no" only at the start.
_NO_CAUTION = ("இல்ல", "illa", "na", "ना")
_NO_EXTRA = _words("no_words", skip=_NO_CAUTION)
_DONT_KNOW_EXTRA = _words("dont_know_words")
# English number words count too (a Hindi call switched to English: "send twelve packs" = 12). Not "one":
# "yes, the same one" is not a quantity.
_EN_NUMBERS = {w: i for i, w in enumerate("x x two three four five six seven eight nine ten eleven twelve thirteen "
                                          "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()) if i >= 2}
_EN_NUMBERS.update({"thirty": 30, "forty": 40, "fifty": 50, "hundred": 100})
_NUM_MAP = {k.lower(): str(v) for k, v in
            {**{k: v for b in _BUNDLES.values() for k, v in b.get("number_words", {}).items() if language.safe_number_word(k)},
             **_EN_NUMBERS}.items()}
_NUM_PATTERN = "|".join(re.escape(k) for k in sorted(_NUM_MAP, key=len, reverse=True))

_ID_YES_RE = re.compile(r"\b(haan|han|haa|haanji|yes|yeah|yep|sahi|bilkul|correct|right|ji haan|ji ha|ha ji|pakka|"
                     r"pakki|theek|thik|haan bolo|bolo ji|boliye|bol raha|bol rahi|bol rahe|main hi|hum hi|speaking|"
                     r"avunu|avnu|sare|aamaam|aamam|aama|sari|howdu|houdu|cheppandi|sollunga|heli|bola)\b|"
                     + _WB_L + r"(" + _MR_YES_EXTRA + r"|" + _TE_YES_EXTRA + r"|" + _TE_GO_AHEAD + r"|हा|बोला|येस|यस)" + _WB_R + r"|"
                     r"हाँ|हां|हा जी|जी हाँ|सही|बिल्कुल|पक्का|ठीक|बोलिए|बोलो जी|बोल रहा|बोल रही|मैं ही|हम ही|"
                     r"अवुनु|अवुनू|अवनु|आमाम|आमा|हौदु|होदु|चेप्पंडि|चेप्पण्डि|सरे|"
                     r"^\W*(ho|हो|हो जी|ho ji)\W*$|"
                     r"^\s*(जी|ji)\W*$", re.I)

_GO_AHEAD_RE = re.compile(_WB_L + r"(" + _TE_GO_AHEAD + r"|हो बोला|हो बोलो|हां बोलो|हाँ बोलो|बोलो|बोला|बोलिए|"
                          r"ho bola|ho bolo|haan bolo)" + _WB_R, re.I)
_DONT_KNOW_RE = re.compile(_WB_L + r"(" + _DONT_KNOW_EXTRA + r")" + _WB_R, re.I)


class _AnyScript:
    """pattern.search(text), and if nothing matched, the same text mapped to Devanagari: STT sometimes writes
    Hindi / Marathi in another script ("हो बोलो" heard as Gujarati "હો બોલો"), and the words still count."""
    def __init__(self, pattern):
        self.pattern = pattern

    def search(self, text: str | None):
        t = text or ""
        m = self.pattern.search(t)
        if m or not re.search(r"[\u0980-\u0D7F]", t):
            return m
        return self.pattern.search(language.to_devanagari(t))


_GO_AHEAD = _AnyScript(_GO_AHEAD_RE)
_ID_YES = _AnyScript(re.compile(_ID_YES_RE.pattern + r"|" + _GO_AHEAD_RE.pattern, re.I))   # a go-ahead confirms the shop
_DONT_KNOW = _AnyScript(_DONT_KNOW_RE)


def _shop_confirmed(s: CallSession) -> bool:
    """Code check before any history is shown: the retailer said yes to the shop question, or
    said the shop's name. "Hello" alone is not a confirmation."""
    said = s.last_retailer_text or ""
    name = s.store.retailer(s.retailer_id)["Retailer_Name"].lower()
    words = [w for w in re.findall(r"[a-z]+", name) if len(w) > 2 and w not in ("store", "stores", "the", "and")]
    if words and all(w in said.lower() for w in words):
        return True
    asked = name.split()[0] in (s.last_agent_text or "").lower()
    question = re.search(r"\b(kaun|who|kya|what|kahan|where|kis)\b|कौन|क्या|कहाँ", said, re.I)
    return bool(asked and _ID_YES.search(said) and not _NO.search(said) and not _DONT_KNOW.search(said) and not question)


def verify_identity(s: CallSession, confirmed: bool) -> dict:
    if s.outcome == "WRONG_PERSON":
        # Privacy first: once someone said they are not the retailer, the call cannot be unlocked.
        return {"ok": False, "error": "identity_declined",
                "message": "This person already said they are not the retailer. Share nothing and end the call."}
    if confirmed and s.last_retailer_text is not None and not _shop_confirmed(s):
        s.log("identity_unconfirmed", heard=s.last_retailer_text)
        name = s.store.retailer(s.retailer_id)["Retailer_Name"]
        return {"ok": False, "error": "shop_not_confirmed",
                "message": f"They have not confirmed this is {name}. Do not mention any history yet. Ask once, "
                           f"gently: \"{name} ही है ना?\" (or in English: \"Is this {name}?\")."}
    if not confirmed and s.last_retailer_text is not None and not NOT_RETAILER.search(s.last_retailer_text):
        # Locking a real owner out on an ambiguous answer is worse than asking once more.
        s.log("identity_unclear", heard=s.last_retailer_text)
        return {"ok": False, "error": "identity_unclear",
                "message": "They did not clearly say this is the wrong shop or a wrong number. If they are ordering "
                           "or speaking for the shop, call verify_identity(confirmed=true); otherwise ask once more "
                           "whether this is the shop."}
    s.identity_checked = True
    s.identity_verified = bool(confirmed)
    s.log("identity", confirmed=bool(confirmed))
    if not confirmed:
        s.outcome = "WRONG_PERSON"
        return {"ok": True, "verified": False,
                "message": "Wrong shop or wrong number. Share no order or purchase details; apologise and "
                           "end_call(WRONG_PERSON)."}
    return {"ok": True, "verified": True, "context": recommend.context_card(s.retailer_id, True, s.store)}


def get_retailer_context(s: CallSession) -> dict:
    if (err := _need_identity(s)):
        return {**err, "context": recommend.context_card(s.retailer_id, False, s.store)}
    return {"ok": True, "context": recommend.context_card(s.retailer_id, True, s.store)}


def _log_lost_demand(s: CallSession, sku_id: str, source: str, **extra) -> None:
    """Retailer asked for something the distributor cannot supply: once per SKU per call."""
    if sku_id in s.lost_demand_logged:
        return
    s.lost_demand_logged.add(sku_id)
    s.oms.add_insight(s.call_id, s.retailer_id, "lost_demand",
                      {"sku_id": sku_id, "reason": "out_of_stock", "source": source, **extra})


def search_products(s: CallSession, query: str) -> dict:
    res = catalog.search(query, s.retailer_id, s.store)
    if res.status in ("not_found", "ambiguous"):
        s.oms.add_insight(s.call_id, s.retailer_id, "search_miss", {"query": query, "status": res.status})
    if res.status == "exact" and res.candidates and res.candidates[0].available_units == 0:
        _log_lost_demand(s, res.candidates[0].sku_id, "search", query=query)
    elif res.status in ("ambiguous", "did_you_mean", "needs_pack_choice"):
        for c in res.candidates:
            if c.available_units == 0:      # they may have meant this pack: logged as possible lost demand
                _log_lost_demand(s, c.sku_id, "search_ambiguous", query=query, confidence="possible")
    return {"ok": True, **res.as_dict()}


_CATEGORY_WORDS = {  # what retailers say -> Category / Brand values in the data
    "oil": ["Coconut oil", "Edible oil"], "tel": ["Coconut oil", "Edible oil"], "nariyal": ["Coconut oil"],
    "coconut": ["Coconut oil"], "cooking": ["Edible oil"], "edible": ["Edible oil"], "khana": ["Edible oil"],
    "food": ["Foods"], "foods": ["Foods"], "oats": ["Foods"], "honey": ["Foods"], "nashta": ["Foods"],
    "hair": ["Personal care", "Coconut oil"], "personal": ["Personal care"], "care": ["Personal care"],
    "deo": ["Personal care"], "serum": ["Personal care"], "gel": ["Personal care"],
}


def list_available_products(s: CallSession, category: str = "") -> dict:
    """In-stock products at this retailer's distributor (never out-of-stock ones), optionally filtered by
    brand or category, ranked by what this retailer buys. At most 4 items; the rest are counted."""
    store = s.store
    in_stock = [sku for sku in store.products if store.available(s.retailer_id, sku) > 0]
    words = catalog.normalise(category or "").split()
    brands = catalog._detect_brands(words)
    cats = {c for w in words for c in _CATEGORY_WORDS.get(w, [])}
    if brands or cats:
        picked = [sku for sku in in_stock if store.products[sku]["Brand"] in brands
                  or (not brands and store.products[sku]["Category"] in cats)]
    else:
        picked = in_stock
    history = store.history_for(s.retailer_id) if s.identity_verified else {}
    picked.sort(key=lambda sku: (sku not in history, -store.available(s.retailer_id, sku), sku))
    groups: dict[str, set] = {}
    for sku in picked:
        p = store.products[sku]
        groups.setdefault(p["Category"], set()).add(p["Brand"])
    items = [{"sku_id": sku, "name": store.products[sku]["display"],
              "price_inr": int(store.products[sku]["Distributor_Billing_Price_INR"]),
              "available_units": store.available(s.retailer_id, sku), "usually_buys": sku in history}
             for sku in picked[:4]]
    return {"ok": True, "filter": category or None,
            "categories": {c: sorted(b) for c, b in sorted(groups.items())},
            "items": items, "more_available": max(0, len(picked) - 4),
            "message": "Answer by brand/category first (e.g. 'Parachute and Nihar coconut oil, Saffola oils and "
                       "oats, Livon and Set Wet personal care'), then name up to these items, and offer to tell more. "
                       "Never mention a product that is not in this list (out-of-stock items are excluded)."}


def check_stock(s: CallSession, sku_id: str) -> dict:
    if sku_id not in s.store.products:
        return {"ok": False, "error": "unknown_sku", "message": "Unknown SKU. Use search_products."}
    st = s.store.stock(s.retailer_id, sku_id)
    out = {"ok": True, "sku_id": sku_id, "name": s.store.products[sku_id]["display"],
           "available_units": int(st["Available_Stock_Units"]), "stock_status": st["Stock_Status"]}
    if out["available_units"] == 0:
        out["alternatives"] = catalog.alternatives(s.retailer_id, sku_id, s.store)
        _log_lost_demand(s, sku_id, "check_stock")
    return out


def _order_op(s: CallSession, fn, *args) -> dict:
    if (err := _need_identity(s)):
        return err
    before = len(s.order.lost_demand)
    try:
        result = fn(*args)
        s.log("order_change", op=fn.__name__, args=list(args), result=result)
        return {**result, "order": s.order.summary()}
    except OrderError as e:
        for ld in s.order.lost_demand[before:]:
            if ld["reason"] == "out_of_stock":
                _log_lost_demand(s, ld["sku_id"], "add_item", requested_units=ld["requested_units"])
            else:   # asked for more than available: shortfall is lost demand too
                s.oms.add_insight(s.call_id, s.retailer_id, "lost_demand", ld)
        s.log("order_rejected", op=fn.__name__, args=list(args), error=e.code)
        return e.as_dict()


_YES_RE = re.compile(r"\b(haan|han|haa|ha|ji|yes|yeah|ok|okay|theek|thik|chalega|bhej|bhejo|bhejiye|de|do|dedo|"
                  r"daal|daalo|dal|add|kar|karo|lagao|laga|sure|done|dono|sab|wahi|same|please|zaroor|"
                  r"avunu|avnu|sare|aamaam|aamam|sari|howdu|houdu)\b|"
                  + _WB_L + r"(" + _MR_YES_EXTRA + r"|" + _TE_YES_EXTRA + r"|येस|यस|ओके|ओक)" + _WB_R + r"|"
                  r"^\W*(ho|हो)\W*$|अवुनु|आमाम|हौदु|होदु|हाँ|हां|जी|ठीक|भेज|डाल|दो|दे दो", re.I)
_SAID_QTY = re.compile(r"\d+|\b(ek|do|teen|char|chaar|paanch|panch|chhe|saat|aath|nau|das|gyarah|barah|bees|"
                  r"pachees|tees|pachas|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|"
                  r"dozen|darjan)\b|"
                  + _WB_L + r"(" + _NUM_PATTERN + r")" + _WB_R + r"|"
                  r"एक|दो|तीन|चार|पांच|पाँच|छह|सात|आठ|नौ|दस|बारह|बीस", re.I)
_NO_PLAIN = re.compile(r"\b(nahi|nahin|nai|no|mat|not|don't|dont|ledu|vaddu|nako|illai|vendam|beda)\b|"
                       + _WB_L + r"(" + _NO_EXTRA + r")" + _WB_R + r"|नहीं|मत", re.I)
_NO_START = re.compile(r"^\W*(" + "|".join(_NO_CAUTION) + r")" + _WB_R, re.I)


_YES = _AnyScript(_YES_RE)


class _NoMatcher:
    """_NO.search(text): a clear "no". Caution words count only at the start of a reply of at most 4 words."""
    def search(self, text: str | None):
        t = text or ""
        return _NO_PLAIN.search(t) or (_NO_START.search(t) if len(t.split()) <= 4 else None)


_NO = _AnyScript(_NoMatcher())


def _has_digits(text: str) -> bool:
    return bool(re.search(r"\d+", _PACK_NUM.sub(" ", text)))


def _mentions_other_product(said: str, sku_id: str, store: Store) -> bool:
    return any(k != sku_id and catalog.mentions(said, k, store) for k in store.products)


def _requested(s: CallSession, sku_id: str) -> bool:
    """Code check that the retailer asked for this product: they named it, or the agent had just
    proposed it and the retailer said yes (or gave a clear yes + digits for it). Unclear audio never counts."""
    said = s.last_retailer_text
    if said is None:
        return True                      # no conversation context (direct tool use, tests)
    if "[low-confidence" in said:
        return False
    if catalog.mentions(said, sku_id, s.store):
        return True
    proposed = bool(s.last_agent_text and catalog.mentions(s.last_agent_text, sku_id, s.store)) \
        or sku_id == s.pending_offer
    if not proposed:
        return False
    if sku_id in s.declined:
        # Declined earlier, but Asha offered it again and they answered with a yes or a quantity ("4 पैकेटें भेज
        # दीजिए"): their own answer reopens it.
        if not ((_YES.search(said) or _SAID_QTY.search(said)) and not _NO.search(said)):
            return False
        s.declined.discard(sku_id)
        s.log("declined_reopened", sku=sku_id, said=said)
    # Clear "yes + digits" for the item just offered (even if another clause says "no discount" / "डिस्काउंट नाही").
    if _YES.search(said) and _has_digits(said) and not _mentions_other_product(said, sku_id, s.store):
        return True
    # A yes, or an answer with a quantity ("2 cans", "das"), to the product the agent just named.
    return bool((_YES.search(said) or _SAID_QTY.search(said)) and not _NO.search(said) and not _DONT_KNOW.search(said))


def _spoken_read_back_ok(s: CallSession) -> bool:
    """Did the agent's last spoken turn contain every line (product + quantity) and the total,
    and did the retailer then say yes? Numbers must appear as digits; otherwise we read back again."""
    said, heard = s.last_agent_text or "", s.last_retailer_text or ""
    if not said or not _YES.search(heard) or _NO.search(heard) or _DONT_KNOW.search(heard):
        return False
    digits = re.sub(r"(?<=\d),(?=\d)", "", said)
    nums = set(re.findall(r"\d+", digits))
    summary = s.order.summary()
    for ln in summary["lines"]:
        if not catalog.mentions(said, ln["sku_id"], s.store) or str(ln["quantity_units"]) not in nums:
            return False
    return str(summary["total_value_inr"]) in nums


_PACK_NUM = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|l|ltr|litre|liter|litres|liters|kg|kilo|g|gm|gram|grams|"
                       r"लीटर|लिटर|किलो|ग्राम|ग्रॅम|मिलीलीटर|एमएल|"
                       r"లీటర్|లీటర్ల|కిలో|గ్రామ్|గ్రాముల|మిల్లీలీటర్|ఎంఎల్)\b", re.I)
_NUM_WORD_RE = re.compile(_WB_L + r"(" + _NUM_PATTERN + r")" + _WB_R, re.I)


def _single_number(said: str | None) -> str | None:
    """The one quantity the retailer just said (digits or Marathi/Telugu number_words, not a pack size), if exactly one."""
    if not said:
        return None
    cleaned = _PACK_NUM.sub(" ", said)
    nums = set(re.findall(r"\d+", cleaned))
    for m in _NUM_WORD_RE.finditer(cleaned):
        nums.add(_NUM_MAP[m.group(1).lower()])
    return nums.pop() if len(nums) == 1 else None


def _qty_only_pack_size(s: CallSession, quantity) -> bool:
    """True if this quantity appears in the conversation only as a pack size ("Saffola Gold 1 liter"
    added as 1 piece). Numbers the agent proposed itself, or said on their own, are fine."""
    said = s.last_retailer_text
    if said is None:
        return False
    q = str(quantity)
    pack_nums = {m.group(1) for m in _PACK_NUM.finditer(said)}
    if q not in pack_nums:
        return False
    free = re.findall(r"\d+", _PACK_NUM.sub(" ", said))
    agent_nums = re.findall(r"\d+", _PACK_NUM.sub(" ", s.last_agent_text or ""))
    return q not in free and q not in agent_nums


def add_item(s: CallSession, sku_id: str, quantity, unit: str = "piece") -> dict:
    if s.number_needs_confirming:
        s.log("order_rejected", op="add_item", args=[sku_id, quantity, unit], error="confirm_number_first")
        return {"ok": False, "error": "confirm_number_first",
                "message": f"The retailer only said \"{s.number_needs_confirming}\" to a yes/no question. Confirm "
                           f"first, e.g. \"{s.number_needs_confirming} packs of ...?\"; add after their yes."}
    if str(unit).lower() not in ("litre", "litres", "liter", "liters", "l", "ltr") and _qty_only_pack_size(s, quantity):
        s.log("order_rejected", op="add_item", args=[sku_id, quantity, unit], error="quantity_is_pack_size")
        return {"ok": False, "error": "quantity_is_pack_size",
                "message": f"The retailer said {quantity} only as the pack size, not how many packs. Ask how many."}
    if sku_id in s.store.products and not _requested(s, sku_id):
        s.log("order_rejected", op="add_item", args=[sku_id, quantity, unit], error="not_requested")
        name = s.store.products[sku_id]["display"]
        why = (f"The retailer already declined {name}; do not offer it again unless they name it." if sku_id in s.declined
               else f"The retailer has not asked for {name} or said yes to it.")
        return {"ok": False, "error": "not_requested",
                "message": f"{why} Respond to what they just said: \"{s.last_retailer_text}\"."}
    said_n = _single_number(s.last_retailer_text)
    if said_n is not None and str(quantity) != said_n and str(unit).lower() not in ("dozen", "darjan"):
        s.log("order_rejected", op="add_item", args=[sku_id, quantity, unit], error="quantity_mismatch")
        return {"ok": False, "error": "quantity_mismatch",
                "message": f"The retailer said {said_n}. Use their number; if it is more than the stock the tool "
                           f"will tell you, and then you tell them how many are available."}
    res = _order_op(s, s.order.add_item, sku_id, quantity, unit)
    if res.get("ok") and s.pending_offer == sku_id:
        s.pending_offer = None
    return res


def update_item(s: CallSession, sku_id: str, quantity, unit: str = "piece") -> dict:
    if sku_id not in s.order.lines:
        return add_item(s, sku_id, quantity, unit)   # a new product: same checks as add_item
    return _order_op(s, s.order.update_item, sku_id, quantity, unit)


def remove_item(s: CallSession, sku_id: str) -> dict:
    return _order_op(s, s.order.remove_item, sku_id)


def _inr(n: int) -> str:
    """Indian digit grouping: 123456 -> 1,23,456."""
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:]); head = head[:-2]
    return ",".join([head] + parts + [tail]) if head else ",".join(parts + [tail])


def spoken_read_back(s: CallSession, language_name: str) -> str:
    """The read-back as it is spoken: one short sentence per item (product, pack, quantity), then the
    total. Unit prices and line values stay on screen and in the order record."""
    summ = s.order.summary()
    lines = language.lines(language_name) if language_name not in ("Hindi", "English") else None
    if lines:
        items = " ".join(lines["readback_item"].format(product=f"{ln['product']} {ln['pack_size']}", qty=ln["quantity_units"])
                         for ln in summ["lines"])
        return f"{lines['readback_intro']} {items} {lines['readback_total_and_ask'].format(total=_inr(summ['total_value_inr']))}"
    if language_name == "Hindi":
        items = " ".join(f"{ln['product']} {ln['pack_size']}, {ln['quantity_units']} पैक।" for ln in summ["lines"])
        return f"आपका ऑर्डर: {items} कुल {_inr(summ['total_value_inr'])} रुपये। यह ऑर्डर कन्फ़र्म कर दूँ?"
    items = " ".join(f"{ln['product']} {ln['pack_size']}, {ln['quantity_units']} packs." for ln in summ["lines"])
    return f"Your order: {items} Total {_inr(summ['total_value_inr'])} rupees. Shall I confirm this order?"


def spoken_confirmation(s: CallSession, language_name: str) -> str:
    """Said once the order is saved: short, since read-back just listed every item."""
    total = _inr(s.order.summary()["total_value_inr"])
    lines = language.lines(language_name) if language_name not in ("Hindi", "English") else None
    if lines:
        summ = s.order.summary()
        items = " ".join(lines["readback_item"].format(product=f"{ln['product']} {ln['pack_size']}", qty=ln["quantity_units"])
                         for ln in summ["lines"])
        return lines["confirmed"].format(total=total, items=items.rstrip(".।"))
    if language_name == "Hindi":
        return f"आपका ऑर्डर कन्फ़र्म हो गया है। कुल {total} रुपये। धन्यवाद जी!"
    return f"Your order is confirmed. Total {total} rupees. Thank you!"


def whatsapp_confirmation(record: dict, language: str) -> str:
    """Mock WhatsApp message to the retailer after confirmation (not sent): from the saved record only."""
    lines = [f"• {ln['product']} {ln['pack_size']} × {ln['quantity_units']} = ₹{_inr(ln['line_value_inr'])}"
             for ln in record["lines"]]
    if language == "Hindi":
        head = ["✅ Marico ऑर्डर कन्फ़र्म", f"{record['retailer_name']} ({record['retailer_id']})",
                f"ऑर्डर नंबर: {record['order_id']}"]
        tail = [f"कुल: ₹{_inr(record['total_value_inr'])}", f"डिस्ट्रीब्यूटर: {record['distributor_id']}",
                "ऑर्डर बदलने के लिए EDIT लिखकर भेजें।"]
    else:
        head = ["✅ Marico order confirmed", f"{record['retailer_name']} ({record['retailer_id']})",
                f"Order ID: {record['order_id']}"]
        tail = [f"Total: ₹{_inr(record['total_value_inr'])}", f"Distributor: {record['distributor_id']}",
                "Reply EDIT to change this order."]
    return "\n".join(head + lines + tail)


def read_back_order(s: CallSession) -> dict:
    if s.identity_verified and s.order.lines and not s.cross_sell_offered and \
            recommend.cross_sell(s.retailer_id, s.store, exclude=set(s.order.lines)):
        return {"ok": False, "error": "cross_sell_first",
                "message": "Before the read-back, call offer_cross_sell once and suggest it in one neutral sentence."}
    return _order_op(s, s.order.read_back)


def confirm_order(s: CallSession) -> dict:
    if (err := _need_identity(s)):
        return err
    try:
        summary = s.order.confirm()
    except OrderError as e:
        s.log("order_rejected", op="confirm", error=e.code)
        if e.code == "needs_read_back" and s.order.lines and _spoken_read_back_ok(s):
            # The agent did read the full order aloud and the retailer said yes: verified from the
            # actual spoken text, so record it as the read-back and confirm.
            _order_op(s, s.order.read_back)
            s.log("read_back_verified_from_speech")
            return confirm_order(s)
        if e.code == "needs_read_back" and s.order.lines:
            # The model skipped the read-back tool: take the snapshot now and make it read it out.
            snap = _order_op(s, s.order.read_back)
            return {"ok": False, "error": "needs_read_back", "read_back": snap,
                    "message": "Not confirmed yet. Read this exact order (every line and the total) to the "
                               "retailer now and ask for a clear yes. Call confirm_order only after that yes."}
        return e.as_dict()
    r = s.store.retailer(s.retailer_id)
    record = {
        "order_id": s.oms.next_order_id(), "call_id": s.call_id, "channel": "ai_telecall",
        "retailer_id": s.retailer_id, "retailer_name": r["Retailer_Name"],
        "distributor_id": r["Distributor_ID"], "lines": summary["lines"],
        "total_value_inr": summary["total_value_inr"], "confirmation_status": "CONFIRMED",
        "confirmed_at": s.oms.now(), "language": s.language,
        "cross_sell": s.cross_sell,
    }
    s.oms.save_order(record)
    s.order_id = record["order_id"]
    if config.WHATSAPP_PREVIEW:
        # Outbox record only: a real integration would send this through the WhatsApp Business API.
        s.oms.add_task(s.call_id, s.retailer_id, "whatsapp_confirmation",
                       {"order_id": record["order_id"], "sent": False,
                        "text": whatsapp_confirmation(record, s.language or "English")})
    s.log("order_confirmed", order_id=record["order_id"], total=record["total_value_inr"])
    return {"ok": True, "order": record,
            "message": "Order placed. Thank the retailer and close the call."}


def offer_cross_sell(s: CallSession) -> dict:
    """Returns the one cross-sell suggestion for this call. Works only once per call."""
    if (err := _need_identity(s)):
        return err
    if not s.order.lines:
        return {"ok": False, "error": "no_main_order",
                "message": "Cross-sell only after the retailer has ordered something. Take their order first."}
    if s.cross_sell_offered:
        return {"ok": False, "error": "already_offered",
                "message": "A cross-sell was already suggested in this call. Do not suggest another."}
    s.cross_sell_offered = True
    s.cross_sell_offered_at = s.last_retailer_text      # the answer must come in a later turn
    pick = recommend.cross_sell(s.retailer_id, s.store, exclude=set(s.order.lines))
    s.log("cross_sell_offered", pick=pick)
    if not pick:
        return {"ok": True, "suggestion": None, "message": "No relevant cross-sell. Move to read-back."}
    s.cross_sell = {"sku_id": pick["sku_id"], "accepted": None}
    file_lines = language.lines(s.language) if s.language not in ("Hindi", "English", "Marathi") else None
    if file_lines and "cross_sell" in file_lines:
        te = file_lines
        tpl = te.get("cross_sell_trial", te["cross_sell"]) if pick.get("is_trial_pack") else te["cross_sell"]
        phrasing = f'Ask: "{tpl.format(product=pick["name"], qty=pick["suggested_qty"])}"'
    elif not pick.get("is_trial_pack"):
        phrasing = (f'Ask in the call language: "Would you like to try {pick["suggested_qty"]} packs of {pick["name"]}?" '
                    f'Do not call it a "trial pack" or "trial size" ("ट्रायल साइज़" / "ट्रायल पैक").')
    else:
        phrasing = "Suggest this trial pack once, briefly and neutrally."
    return {"ok": True, "suggestion": pick,
            "message": f"{phrasing} Do not claim what other shops buy or like (no data supports that). "
                       f"If declined, accept gracefully."}


def record_cross_sell_response(s: CallSession, accepted: bool) -> dict:
    if not s.cross_sell:
        return {"ok": False, "error": "no_cross_sell", "message": "No cross-sell was offered."}
    if s.cross_sell_offered_at == s.last_retailer_text:
        return {"ok": False, "error": "not_asked_yet",
                "message": "You have not asked the retailer yet. Say the suggestion now and wait for their answer."}
    s.cross_sell["accepted"] = bool(accepted)
    s.log("cross_sell_response", accepted=bool(accepted))
    return {"ok": True}


def schedule_callback(s: CallSession, when: str, reason: str = "") -> dict:
    task = s.oms.add_task(s.call_id, s.retailer_id, "callback", {"when": when, "reason": reason})
    s.outcome = s.outcome or "CALLBACK"
    s.log("callback", when=when, reason=reason)
    return {"ok": True, "task": task, "message": "Confirm the callback time to the retailer and close politely."}


def discount_followup(s: CallSession, said: str) -> dict:
    """Price objection: the retailer declined after a discount refusal. A sales rep follows up (visit list)."""
    if not any(e["kind"] == "discount_followup" for e in s.events):
        s.oms.add_task(s.call_id, s.retailer_id, "discount_followup",
                       {"reason": "Discount request: follow up", "retailer_said": said,
                        "order_value_inr": s.order.summary()["total_value_inr"] if s.order.lines else 0})
        s.log("discount_followup", said=said)
    return {"ok": True}


def request_language_callback(s: CallSession, lang: str) -> dict:
    """The retailer asked for a language the agent cannot speak: a human calls back in it (once per call)."""
    if not any(e["kind"] == "language_callback" for e in s.events):
        s.oms.add_task(s.call_id, s.retailer_id, "language_callback", {"language": lang})
        s.log("language_callback", language=lang)
    return {"ok": True}


def log_complaint(s: CallSession, description: str) -> dict:
    task = s.oms.add_task(s.call_id, s.retailer_id, "complaint",
                          {"description": description, "escalated_to": "sales_representative"})
    s.log("complaint", description=description)
    return {"ok": True, "task": task,
            "message": "Acknowledge and apologise. Say a sales representative will contact them about it. "
                       "Do not promise refunds or credits. Ask if they still want to place today's order."}


def escalate_to_human(s: CallSession, reason: str) -> dict:
    """Escalation ticket for the human rep. Always carries any order still waiting for confirmation and
    the last few lines of the conversation, so nothing the retailer said is lost."""
    pending = s.order.summary() if s.order.lines and not s.order_id else None
    said = [e for e in s.events if e["kind"] in ("heard", "said")][-6:]
    task = s.oms.add_task(s.call_id, s.retailer_id, "escalation",
                          {"reason": reason, "pending_order": pending, "confirmed_order_id": s.order_id,
                           "recent_conversation": [f"{'retailer' if e['kind'] == 'heard' else 'agent'}: {e['text']}"
                                                   for e in said]})
    s.outcome = "ESCALATED" if not s.order_id else s.outcome
    s.log("escalation", reason=reason)
    msg = "Tell the retailer a sales representative will call them back. Do not obstruct."
    if pending:
        msg = ("An order is waiting for confirmation (it is in the escalation ticket). Before handing over, ask: "
               "should I confirm today's order first? If yes, read it back and confirm_order; then tell them a sales "
               "representative will call them back.")
    return {"ok": True, "task": task, "message": msg}


def set_do_not_call(s: CallSession, reason: str = "") -> dict:
    s.oms.add_task(s.call_id, s.retailer_id, "do_not_call", {"reason": reason})
    s.store.retailer(s.retailer_id)["Do_Not_Call"] = True  # in-memory; production writes to CRM
    s.outcome = "DNC"
    s.log("do_not_call", reason=reason)
    return {"ok": True, "message": "Apologise for the disturbance, confirm they will not be called again, end."}


INSIGHT_KINDS = ("competitor_promotion", "demand_signal", "discount_request", "feedback", "other")


def log_market_insight(s: CallSession, kind: str = "other", details: str = "", **extra) -> dict:
    """Never fails: unknown kinds become "other", extra arguments go into the details, and the same kind
    is stored once per call. (Live bug, 10 Dec: s.log(kind=...) clashed with log()'s own `kind`, so every
    call raised and the agent told the retailer the system was not accepting the request.)"""
    kind = kind if kind in INSIGHT_KINDS else "other"
    details = " ".join(str(v) for v in [details, *extra.values()] if v).strip()
    if any(e["kind"] == "insight" and e.get("insight_kind") == kind for e in s.events):
        return {"ok": True, "message": "Already noted in this call. Do not mention it again; continue."}
    s.log("insight", insight_kind=kind, details=details)
    s.oms.add_insight(s.call_id, s.retailer_id, kind, {"details": details})
    return {"ok": True, "message": "Noted. Thank them for the information; do not force an order."}


# Outcomes for which ending with unconfirmed items is legitimate (the retailer moved on).
_CAN_DROP_ITEMS = {"CALLBACK", "ESCALATED", "DNC", "WRONG_PERSON", "DECLINED", "DECLINED_PRICE"}


def end_call(s: CallSession, outcome: str) -> dict:
    outcome = outcome.upper()
    if outcome not in OUTCOMES:
        return {"ok": False, "error": "bad_outcome", "message": f"Outcome must be one of {sorted(OUTCOMES)}."}
    if outcome == "ORDER_PLACED" and not s.order_id:
        return {"ok": False, "error": "no_order", "message": "No order was confirmed in this call."}
    needs = {"CALLBACK": "callback", "ESCALATED": "escalation", "DNC": "do_not_call"}.get(outcome)
    if needs and not any(e["kind"] == needs for e in s.events):
        # An outcome must be backed by its record (CS04 run, 9 Dec: end_call(CALLBACK) with nothing booked).
        return {"ok": False, "error": "outcome_not_backed",
                "message": f"No {needs.replace('_', ' ')} was recorded in this call, so it cannot end as {outcome}. "
                           f"Continue the conversation: ask the retailer what they need."}
    if s.order.lines and not s.order_id and outcome not in _CAN_DROP_ITEMS:
        return {"ok": False, "error": "unconfirmed_order",
                "message": "The order has items that were never confirmed. Read the order back and ask for "
                           "confirmation. Only if the retailer says they do not want it, end with DECLINED."}
    return close_call(s, outcome)


def close_call(s: CallSession, outcome: str) -> dict:
    """Always closes (also used when the retailer hangs up). Unconfirmed items are logged, not ordered."""
    if s.order.lines and not s.order_id:
        s.oms.add_insight(s.call_id, s.retailer_id, "unconfirmed_order_dropped",
                          {"lines": dict(s.order.lines), "outcome": outcome})
    s.outcome = s.outcome if s.outcome in ("DNC", "WRONG_PERSON") else outcome
    s.oms.save_call(s.call_id, s.retailer_id, {"outcome": s.outcome, "order_id": s.order_id,
                                                "events": s.events, "language": s.language,
                                                "duration_s": round(time.time() - s.started_at, 1)})
    s.log("call_ended", outcome=s.outcome)
    return {"ok": True, "outcome": s.outcome}


# ----------------------------------------------------------------------------- registry
def _schema(name, description, props=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}


_SKU = {"type": "string", "description": "SKU_ID from search_products or the context card, e.g. P001"}
_QTY = {"type": "integer", "description": "Exact quantity the retailer stated. Never estimate."}
_UNIT = {"type": "string", "description": "Unit as the retailer said it: piece, dozen, litre, box..."}

TOOL_SCHEMAS = [
    _schema("verify_identity", "Record whether the person confirmed they are the named retailer/owner.",
            {"confirmed": {"type": "boolean"}}, ["confirmed"]),
    _schema("get_retailer_context", "Retailer profile, due products, suggested quantities, stock, cross-sell."),
    _schema("search_products", "Find SKUs for what the retailer said. Pass only the product words, not quantity.",
            {"query": {"type": "string"}}, ["query"]),
    _schema("check_stock", "Distributor stock for a SKU.", {"sku_id": _SKU}, ["sku_id"]),
    _schema("list_available_products", "What can they order? In-stock products at their distributor, optionally "
            "for a brand or category the retailer named (e.g. 'oil', 'Saffola', 'personal care'). Max 4 items.",
            {"category": {"type": "string", "description": "Brand or category words the retailer used; empty for all"}}),
    _schema("add_item", "Add units of a SKU to the order (adds to any existing quantity).",
            {"sku_id": _SKU, "quantity": _QTY, "unit": _UNIT}, ["sku_id", "quantity"]),
    _schema("update_item", "Set the quantity of a SKU already in the order (replaces old quantity).",
            {"sku_id": _SKU, "quantity": _QTY, "unit": _UNIT}, ["sku_id", "quantity"]),
    _schema("remove_item", "Remove a SKU from the order.", {"sku_id": _SKU}, ["sku_id"]),
    _schema("read_back_order", "Get the full order with prices and total to read back before confirming."),
    _schema("confirm_order", "Place the order. Only after read-back AND explicit retailer confirmation."),
    _schema("offer_cross_sell", "Get the single cross-sell suggestion for this call (once only, after main order)."),
    _schema("record_cross_sell_response", "Record if the retailer accepted the cross-sell.",
            {"accepted": {"type": "boolean"}}, ["accepted"]),
    _schema("schedule_callback", "Create a callback task.",
            {"when": {"type": "string", "description": "Time the retailer asked for, e.g. 'today after 5 PM'"},
             "reason": {"type": "string"}}, ["when"]),
    _schema("log_complaint", "Record a complaint (e.g. wrong previous delivery); escalates to a human.",
            {"description": {"type": "string"}}, ["description"]),
    _schema("escalate_to_human", "Hand over to a human sales representative.",
            {"reason": {"type": "string"}}, ["reason"]),
    _schema("set_do_not_call", "Retailer asked not to be called again.", {"reason": {"type": "string"}}),
    _schema("log_market_insight", "Record market information (competitor promotion, demand signal, "
            "discount request, feedback).",
            {"kind": {"type": "string", "enum": ["competitor_promotion", "demand_signal", "discount_request",
                                                  "feedback", "other"]},
             "details": {"type": "string"}}, ["kind", "details"]),
    _schema("end_call", "End the call with its outcome.",
            {"outcome": {"type": "string", "enum": sorted(OUTCOMES)}}, ["outcome"]),
]

TOOL_FUNCS = {
    "verify_identity": verify_identity, "get_retailer_context": get_retailer_context,
    "search_products": search_products, "check_stock": check_stock,
    "list_available_products": list_available_products, "add_item": add_item,
    "update_item": update_item, "remove_item": remove_item, "read_back_order": read_back_order,
    "confirm_order": confirm_order, "offer_cross_sell": offer_cross_sell,
    "record_cross_sell_response": record_cross_sell_response, "schedule_callback": schedule_callback,
    "log_complaint": log_complaint, "escalate_to_human": escalate_to_human,
    "set_do_not_call": set_do_not_call, "log_market_insight": log_market_insight, "end_call": end_call,
}


def call_tool(s: CallSession, name: str, args: dict) -> dict:
    """Single entry point used by the agent loop. Bad names/args become errors, not crashes."""
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        return {"ok": False, "error": "unknown_tool", "message": f"No tool named {name}."}
    try:
        return fn(s, **(args or {}))
    except TypeError as e:
        return {"ok": False, "error": "bad_arguments", "message": str(e)}
