"""SKU search: turns what a retailer says into real SKU IDs.

The LLM is never allowed to invent a SKU code - it must call `search()`.

Resolution order (cheapest first, same shape as the production design):
  1. normalise text (lowercase, Devanagari brand words -> Latin)
  2. detect brand (fuzzy, tolerant to speech-to-text errors) and product keywords
  3. filter by size ("500 ml", "aadha litre"), relative size ("chhoti"), price ("20 wala")
  4. detect total volume requests ("10 litre Saffola Gold") -> pack choice needed
  5. attach stock at the retailer's distributor, rank what the retailer usually buys first
Result status: exact | ambiguous | needs_pack_choice | not_found. The agent must ask
whenever the status is not "exact" - it never guesses.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from app.data import Store, get_store

# ---------------------------------------------------------------------------
# Vocabulary. In production these lists are data per region/language, not code.
# ---------------------------------------------------------------------------
DEVANAGARI_MAP = {
    "पैराशूट": "parachute", "सफोला": "saffola", "सफ़ोला": "saffola", "लिवॉन": "livon",
    "लिवोन": "livon", "सेट वेट": "set wet", "निहार": "nihar", "नारियल": "nariyal",
    "तेल": "tel", "ओट्स": "oats", "मसाला": "masala", "शहद": "shahad", "हनी": "honey",
    "गोल्ड": "gold", "एक्टिव": "active", "सीरम": "serum", "जेल": "gel", "डियो": "deo",
    "क्रीम": "cream", "छोटा": "chhota", "छोटी": "chhoti", "बड़ा": "bada", "बड़ी": "badi",
    "बोतल": "bottle", "लीटर": "litre", "आधा": "aadha", "वाला": "wala", "वाली": "wali",
    "चमेली": "chameli", "एलोवेरा": "aloe",
    # number and size words as Sarvam STT writes them
    "एक": "ek", "पाँच": "paanch", "पांच": "paanch", "पाच": "paach", "किलो": "kilo", "ग्राम": "g", "ग्रॅम": "g",
    "मिलीलीटर": "ml", "एमएल": "ml", "लिटर": "litre", "हाफ": "half",
    # Telugu brand/unit words (must precede combining-mark strip in normalise)
    "పారాచూట్": "parachute", "సఫోలా": "saffola", "నిహార్": "nihar", "లివాన్": "livon", "సెట్ వెట్": "set wet",
    "గోల్డ్": "gold", "యాక్టివ్": "active", "ఓట్స్": "oats", "మసాలా": "masala", "హనీ": "honey", "తేనె": "honey",
    "పీనట్": "peanut", "బటర్": "butter", "సీరమ్": "serum", "జెల్": "gel", "డియో": "deo", "క్రీమ్": "cream",
    "జాస్మిన్": "jasmine", "మల్లె": "jasmine", "అలోవెరా": "aloe", "కొబ్బరి": "coconut", "నూనె": "oil",
    "చిన్న": "chhoti", "పెద్ద": "badi", "బాటిల్": "bottle", "లీటర్ల": "litre", "లీటర్": "litre", "అర": "aadha",
    "కిలో": "kilo", "గ్రాముల": "g", "గ్రామ్": "g", "మిల్లీలీటర్": "ml", "ఎంఎల్": "ml",
}


def _file_catalog_words() -> dict[str, str]:
    """Brand / unit words in each language's own script, from the optional "catalog_words" map of
    data/<language>_lines.json (e.g. {"பாராசூட்": "parachute"}): STT writes brands in the spoken script."""
    from app import language
    return {k: v for b in language.bundles().values() for k, v in b.get("catalog_words", {}).items()}


# Brand / product / unit words as Sarvam saaras:v4 writes them inside Kannada, Malayalam, Gujarati, Bengali and
# Assamese sentences (spellings from live STT output, 10 Dec; variants added).
NATIVE_CATALOG_WORDS = {
    # Kannada
    "ಪಾರಾಶೂಟ್": "parachute", "ಪ್ಯಾರಾಶೂಟ್": "parachute", "ಪ್ಯಾರಾಚೂಟ್": "parachute", "ಸಫೋಲಾ": "saffola",
    "ಸಫೊಲಾ": "saffola", "ಲಿವಾನ್": "livon", "ಲಿವೋನ್": "livon", "ಸೆಟ್ ವೆಟ್": "set wet", "ನಿಹಾರ್": "nihar",
    "ಕೋಕೊನಟ್": "coconut", "ಕೊಕೊನಟ್": "coconut", "ತೆಂಗಿನ": "coconut", "ಆಯಿಲ್": "oil", "ಎಣ್ಣೆ": "oil",
    "ಗೋಲ್ಡ್": "gold", "ಓಟ್ಸ್": "oats", "ಹನಿ": "honey", "ಜೇನು": "honey", "ಮಸಾಲಾ": "masala", "ಸೀರಮ್": "serum",
    "ಜೆಲ್": "gel", "ಕ್ರೀಮ್": "cream", "ಆಕ್ಟಿವ್": "active", "ಮಿಲಿಲೀಟರ್": "ml", "ಎಂಎಲ್": "ml", "ಲೀಟರ್": "litre",
    "ಕಿಲೋ": "kilo", "ಕೆಜಿ": "kilo", "ಗ್ರಾಂ": "g", "ಬಾಟಲ್": "bottle", "ಅಲೋವೆರಾ": "aloe", "ಜಾಸ್ಮಿನ್": "jasmine",
    "ಪೀನಟ್": "peanut", "ಬಟರ್": "butter", "ಡಿಯೋ": "deo",
    # Malayalam
    "പാരാഷൂട്ട്": "parachute", "പാരച്യൂട്ട്": "parachute", "സഫോല": "saffola", "സഫോള": "saffola",
    "ലിവോൺ": "livon", "സെറ്റ് വെറ്റ്": "set wet", "നിഹാർ": "nihar", "കോക്കനട്ട്": "coconut", "തേങ്ങ": "coconut",
    "ഓയിൽ": "oil", "എണ്ണ": "oil", "ഗോൾഡ്": "gold", "ഓട്സ്": "oats", "ഹണി": "honey", "തേൻ": "honey",
    "മസാല": "masala", "സീറം": "serum", "സിറം": "serum", "ജെൽ": "gel", "ക്രീം": "cream", "ആക്ടീവ്": "active",
    "മില്ലിലിറ്റർ": "ml", "എംഎൽ": "ml", "ലിറ്റർ": "litre", "കിലോ": "kilo", "ഗ്രാം": "g", "ബോട്ടിൽ": "bottle",
    "കുപ്പി": "bottle", "അലോവേര": "aloe", "ജാസ്മിൻ": "jasmine", "പീനട്ട്": "peanut", "ബട്ടർ": "butter", "ഡിയോ": "deo",
    # Gujarati
    "પેરાશૂટ": "parachute", "પેરાશુટ": "parachute", "સફોલા": "saffola", "લિવોન": "livon", "સેટ વેટ": "set wet",
    "નિહાર": "nihar", "કોકોનટ": "coconut", "નાળિયેર": "coconut", "ઓઇલ": "oil", "તેલ": "oil", "ગોલ્ડ": "gold",
    "ઓટ્સ": "oats", "હની": "honey", "મસાલા": "masala", "સીરમ": "serum", "જેલ": "gel", "ક્રીમ": "cream",
    "એક્ટિવ": "active", "મિલીલીટર": "ml", "એમએલ": "ml", "લિટરના": "litre", "લિટર": "litre", "લીટર": "litre",
    "કિલો": "kilo", "ગ્રામ": "g", "બોટલ": "bottle", "એલોવેરા": "aloe", "જાસ્મિન": "jasmine", "પીનટ": "peanut",
    "બટર": "butter", "ડીઓ": "deo",
    # Tamil
    "பாரஷூட்": "parachute", "பாராசூட்": "parachute", "பாராஷூட்": "parachute", "சஃபோலா": "saffola", "சபோலா": "saffola",
    "கோல்ட்": "gold", "லிவோன்": "livon", "நிஹார்": "nihar", "நேச்சுரல்ஸ்": "naturals", "கோகோனட்": "coconut",
    "ஆயில்": "oil", "ஓட்ஸ்": "oats", "மில்லிலிட்டர்": "ml", "மில்லி லிட்டர்": "ml", "லிட்டர்": "litre",
    "கிலோகிராம்": "kilo", "கிலோ": "kilo", "சீரம்": "serum",
    # Odia
    "ପାରାଚୁଟ୍": "parachute", "ପାରାସୁଟ୍": "parachute", "କୋକୋନଟ୍": "coconut", "ଅଏଲ୍": "oil", "ମିଲିଲିଟର୍": "ml",
    "ମିଲିଲିଟର": "ml", "ମିଲିଟର୍": "ml", "ସଫୋଲା": "saffola", "ସେଫୋଲା": "saffola", "ଗୋଲ୍ଡ": "gold", "ଲିଟର": "litre",
    "ଲିଭୋନ୍": "livon", "ସିରମ୍": "serum", "ନିହାର": "nihar", "ନ୍ୟାଚୁରାଲ୍ସ": "naturals", "ଓଟ୍ସ": "oats",
    "କିଲୋଗ୍ରାମ": "kilo",
    # Punjabi
    "ਪੈਰਾਸ਼ੂਟ": "parachute", "ਕੋਕੋਨਟ": "coconut", "ਆਇਲ": "oil", "ਮਿਲੀਲੀਟਰ": "ml", "ਸਫੋਲਾ": "saffola",
    "ਸਫੋਨਾ": "saffola", "ਗੋਲਡ": "gold", "ਲੀਟਰ": "litre", "ਲਿਵੋਨ": "livon", "ਸੀਰਮ": "serum", "ਨਿਹਾਰ": "nihar",
    "ਨਿਹਾਲ": "nihar", "ਨੈਚੁਰਲਸ": "naturals", "ਓਟਸ": "oats", "ਕਿਲੋਗ੍ਰਾਮ": "kilo",
    # Bengali and Assamese (same script; ৰ ৱ are Assamese)
    "প্যারাশুট": "parachute", "পেৰাচুট": "parachute", "পেরাসুট": "parachute", "সফলা": "saffola", "সাফোলা": "saffola",
    "সফোলা": "saffola", "লিভন": "livon", "লিভোন": "livon", "সেট ওয়েট": "set wet", "নিহার": "nihar",
    "কোকোনাট": "coconut", "নারকেল": "coconut", "নাৰিকল": "coconut", "অয়েল": "oil", "তেল": "oil", "গোল্ড": "gold",
    "ওটস": "oats", "হানি": "honey", "মধু": "honey", "মশলা": "masala", "মসলা": "masala", "সিরাম": "serum", "জেল": "gel",
    "ক্রিম": "cream", "অ্যাক্টিভ": "active", "মিলিলিটার": "ml", "এমএল": "ml", "লিটার": "litre", "লিটাৰ": "litre",
    "কেজি": "kilo", "কিলো": "kilo", "গ্রাম": "g", "গ্ৰাম": "g", "বোতল": "bottle", "অ্যালোভেরা": "aloe",
    "জেসমিন": "jasmine", "পিনাট": "peanut", "বাটার": "butter",
}
DEVANAGARI_MAP.update(NATIVE_CATALOG_WORDS)
DEVANAGARI_MAP.update(_file_catalog_words())

BRANDS = {
    "parachute": "Parachute", "saffola": "Saffola", "livon": "Livon",
    "setwet": "Set Wet", "nihar": "Nihar",
}

# keyword -> words that must appear in the product name / category for a hit
KEYWORDS = {
    "gold": ["gold"], "active": ["active"], "oats": ["oats"], "masala": ["masala"],
    "honey": ["honey"], "shahad": ["honey"], "peanut": ["peanut"], "butter": ["peanut"],
    "serum": ["serum"], "gel": ["gel"], "deo": ["deodorant"], "deodorant": ["deodorant"],
    "cream": ["hair cream"], "jasmine": ["jasmine"], "chameli": ["jasmine"],
    "aloe": ["aloe"], "naturals": ["naturals"],
    "nariyal": ["coconut oil"], "coconut": ["coconut oil"],
    "tel": ["oil"], "oil": ["oil"], "cooking": ["edible oil"], "khana": ["edible oil"],
}

SMALL_WORDS = {"chhota", "chhoti", "chota", "choti", "small", "chhote"}
BIG_WORDS = {"bada", "badi", "bade", "big", "large", "bigger"}
LIQUID_WORDS = {"bottle", "botal"}
SIZE_WORDS = {  # phrase -> (value, unit)
    "aadha litre": (500, "ml"), "aadha liter": (500, "ml"), "half litre": (500, "ml"),
    "half liter": (500, "ml"), "ek litre": (1000, "ml"), "ek liter": (1000, "ml"),
    "one litre": (1000, "ml"), "one liter": (1000, "ml"), "paanch litre": (5000, "ml"),
    "ek kilo": (1000, "g"), "aadha kilo": (500, "g"),
}
UNIT_RE = r"(ml|l|ltr|litre|liter|litres|liters|g|gm|gms|gram|grams|kg|kilo)"


@dataclass
class Candidate:
    sku_id: str
    name: str
    pack_size: str
    billing_price_inr: int
    mrp_inr: int
    available_units: int
    stock_status: str
    usually_buys: bool = False

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class SearchResult:
    status: str                       # exact | ambiguous | needs_pack_choice | did_you_mean | not_found
    query: str
    candidates: list[Candidate] = field(default_factory=list)
    likely: str | None = None         # SKU this retailer usually buys, if exactly one
    pack_options: list[dict] = field(default_factory=list)  # for needs_pack_choice
    message: str = ""

    def as_dict(self) -> dict:
        return {
            "status": self.status, "query": self.query, "message": self.message,
            "likely": self.likely, "pack_options": self.pack_options,
            "candidates": [c.as_dict() for c in self.candidates],
        }


# ---------------------------------------------------------------------------
def normalise(text: str) -> str:
    t = text.lower()
    for dev, lat in sorted(DEVANAGARI_MAP.items(), key=lambda kv: -len(kv[0])):
        t = t.replace(dev, f" {lat} ")
    t = t.replace("set wet", "setwet").replace("set what", "setwet").replace("set-wet", "setwet")
    t = re.sub(r"(\d)\s*(ml|ltr|l|g|gm|kg)\b", r"\1 \2", t)  # "500ml" -> "500 ml"
    t = re.sub(r"[^\w\s.]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _size_to_base(value: float, unit: str) -> tuple[float, str]:
    unit = unit.lower()
    if unit in ("l", "ltr", "litre", "liter", "litres", "liters"):
        return value * 1000, "ml"
    if unit in ("kg", "kilo"):
        return value * 1000, "g"
    if unit in ("gm", "gms", "gram", "grams"):
        return value, "g"
    return value, unit


def _parse_size(q: str) -> tuple[float, str] | None:
    for phrase, size in SIZE_WORDS.items():
        if phrase in q:
            return size
    m = re.search(rf"(\d+(?:\.\d+)?)\s*{UNIT_RE}\b", q)
    if m:
        return _size_to_base(float(m.group(1)), m.group(2))
    return None


def _parse_price(q: str) -> int | None:
    m = re.search(r"(?:rs\.?\s*|₹\s*)?(\d+)\s*(?:wala|wali|wale|rupaye|rupee|rupees|rs)\b", q)
    return int(m.group(1)) if m else None


def _detect_brands(tokens: list[str]) -> set[str]:
    found = set()
    for tok in tokens:
        match = difflib.get_close_matches(tok, BRANDS.keys(), n=1, cutoff=0.75)
        if match:
            found.add(BRANDS[match[0]])
    return found


def mentions(text: str, sku_id: str, store: Store | None = None) -> bool:
    """Does the text name this product's brand, or a distinctive product word (oats, serum, honey...)?
    Brand-level is enough here: picking the exact pack is search's job."""
    store = store or get_store()
    p = store.products[sku_id]
    tokens = normalise(text or "").split()
    if p["Brand"] in _detect_brands(tokens):
        return True
    name = f"{p['Product_Name']} {p['Category']}".lower()
    return any(t in KEYWORDS and t not in ("tel", "oil") and any(w in name for w in KEYWORDS[t]) for t in tokens)


def _keyword_hits(tokens: list[str]) -> list[list[str]]:
    hits = []
    for tok in tokens:
        if tok in KEYWORDS:
            hits.append(KEYWORDS[tok])
        else:
            m = difflib.get_close_matches(tok, KEYWORDS.keys(), n=1, cutoff=0.85)
            if m and len(tok) > 3:
                hits.append(KEYWORDS[m[0]])
    return hits


_FILLER = {"wala", "wali", "waala", "bhej", "bhejo", "dena", "chahiye", "piece", "pieces", "bottle", "litre",
           "liter", "packet", "pack", "dabba", "aur", "bhi", "haan", "nahi", "please", "send", "want", "need"}


def _near_brand(tokens: list[str]) -> tuple[str, str] | None:
    """A word that is probably a misheard brand ("safe"/"safal" -> Saffola, "parasoot" -> Parachute):
    same first three letters, or similarity >= 0.5. Only used when no brand was recognised."""
    best = None
    for tok in tokens:
        if len(tok) < 4 or tok in KEYWORDS or tok in _FILLER:
            continue
        for key, brand in BRANDS.items():
            r = difflib.SequenceMatcher(None, tok, key).ratio()
            if tok[:3] == key[:3] or r >= 0.6:
                if best is None or r > best[2]:
                    best = (tok, brand, r)
    return (best[0], best[1]) if best else None


def near_misses(text: str, store: Store | None = None) -> str:
    """Per-turn hint for the agent when the retailer probably said a brand that STT misheard."""
    tokens = normalise(text or "").split()
    if _detect_brands(tokens):
        return ""
    hit = _near_brand(tokens)
    if not hit:
        return ""
    heard, brand = hit
    return (f"The retailer said '{heard}', which may be a misheard '{brand}'. Do not assume: call search_products "
            f"and ask them to confirm, e.g. 'क्या आपका मतलब {brand} से है?'.")


def search(query: str, retailer_id: str | None = None, store: Store | None = None) -> SearchResult:
    """Search; if no brand was recognised but a word looks like a misheard brand, search for that brand
    instead and return status did_you_mean, so the agent confirms rather than guesses."""
    res = _search(query, retailer_id, store)
    tokens = normalise(query).split()
    if res.status == "exact" or _detect_brands(tokens):
        return res
    hit = _near_brand(tokens)
    if not hit:
        return res
    heard, brand = hit
    fixed = " ".join(brand.lower().replace(" ", "") if t == heard else t for t in tokens)
    alt = _search(fixed, retailer_id, store)
    if alt.status == "not_found":
        return res
    names = ", ".join(f"{c.name} {c.pack_size}" for c in alt.candidates[:3])
    alt.status = "did_you_mean"
    alt.query = query
    alt.message = (f"Not sure: heard '{heard}'. Ask if they mean {brand} (closest: {names}). Add nothing until "
                   f"they confirm the product.")
    return alt


def _search(query: str, retailer_id: str | None = None, store: Store | None = None) -> SearchResult:
    store = store or get_store()
    q = normalise(query)
    tokens = q.split()
    products = list(store.products.values())

    brands = _detect_brands(tokens)
    kw_hits = _keyword_hits(tokens)

    # --- score products by brand + keywords -----------------------------------
    def score(p: dict) -> int:
        s = 0
        if p["Brand"] in brands:
            s += 2
        name, category = p["Product_Name"].lower(), p["Category"].lower()
        for needles in kw_hits:
            if needles == ["oil"]:                      # generic "tel"/"oil": weak either way
                s += 1 if ("oil" in name or "oil" in category) else 0
            elif needles == ["edible oil"]:             # "cooking oil" names a category
                s += 3 if "edible oil" in category else 0
            elif any(n in name for n in needles):
                s += 3          # word is in the product's own name: strong signal
            elif any(n in category for n in needles):
                s += 1          # only the category matches: weaker (variants rank lower)
        return s

    scored = [(score(p), p) for p in products]
    best = max(s for s, _ in scored)
    if best == 0:
        # last resort: fuzzy on whole product names (handles odd STT output)
        names = {p["Product_Name"].lower(): p for p in products}
        close = difflib.get_close_matches(q, names.keys(), n=3, cutoff=0.6)
        pool = [names[c] for c in close]
    else:
        pool = [p for s, p in scored if s == best]
        # brand mentioned explicitly -> never leak other brands into the pool
        if brands:
            pool = [p for p in pool if p["Brand"] in brands] or pool

    if not pool:
        return SearchResult("not_found", query, message="No product matched. Ask the retailer to rephrase.")

    # --- liquid hint -------------------------------------------------------------
    if set(tokens) & LIQUID_WORDS:
        pool = [p for p in pool if p["size_unit"] == "ml"] or pool

    # --- explicit size / total volume -------------------------------------------
    size = _parse_size(q)
    price = _parse_price(q)
    pack_options: list[dict] = []
    if size is None and price is None:
        # bare number ("parachute tel 500"): use it only if it matches a pack size
        for n in re.findall(r"\b(\d+)\b", q):
            as_size = [p for p in pool if p["size_value"] == int(n)]
            if as_size:
                pool = as_size
                break
    if size is None and price is not None:
        # "500 wala": a size if some candidate has that size, else a price reference
        as_size = [p for p in pool if p["size_value"] == price]
        if as_size:
            pool = as_size
        else:
            pool = [p for p in pool if abs(p["MRP_INR"] - price) <= max(5, 0.1 * price)] or []
    elif size is not None:
        value, unit = size
        same = [p for p in pool if p["size_unit"] == unit and p["size_value"] == value]
        if same:
            pool = same
        else:
            # total volume, e.g. 10 litre: offer packs that divide it exactly
            for p in pool:
                if p["size_unit"] == unit and value % p["size_value"] == 0:
                    pack_options.append({"sku_id": p["SKU_ID"], "pack_size": p["Pack_Size"],
                                         "units_needed": int(value // p["size_value"])})
            if not pack_options:
                pool = []

    # --- relative size -------------------------------------------------------------
    if pool and not pack_options:
        if set(tokens) & SMALL_WORDS:
            smallest = min(p["size_value"] for p in pool)
            pool = [p for p in pool if p["size_value"] == smallest]
        elif set(tokens) & BIG_WORDS:
            largest = max(p["size_value"] for p in pool)
            pool = [p for p in pool if p["size_value"] == largest]

    if not pool:
        return SearchResult("not_found", query, message="No pack matches that size/price. Ask which pack size.")

    # --- build candidates with stock + personal ranking ---------------------------
    bought = set(store.history_for(retailer_id)) if retailer_id else set()
    cands = []
    for p in pool:
        st = store.stock(retailer_id, p["SKU_ID"]) if retailer_id else {"Available_Stock_Units": 0, "Stock_Status": "unknown"}
        cands.append(Candidate(
            sku_id=p["SKU_ID"], name=p["Product_Name"], pack_size=p["Pack_Size"],
            billing_price_inr=int(p["Distributor_Billing_Price_INR"]), mrp_inr=int(p["MRP_INR"]),
            available_units=int(st["Available_Stock_Units"]), stock_status=st["Stock_Status"],
            usually_buys=p["SKU_ID"] in bought,
        ))
    cands.sort(key=lambda c: (not c.usually_buys, c.available_units == 0, c.sku_id))

    if pack_options:
        stock = {c.sku_id: c.available_units for c in cands}
        for o in pack_options:
            o["available_units"] = stock.get(o["sku_id"], 0)
            o["enough_stock"] = o["available_units"] >= o["units_needed"]
        opts = " or ".join(f"{o['units_needed']} x {o['pack_size']} ({o['available_units']} in stock)"
                           for o in pack_options)
        return SearchResult("needs_pack_choice", query, cands, pack_options=pack_options,
                            message=f"Retailer gave a total volume. Do not add anything yet. Ask which packs "
                                    f"they want: {opts}. Use these stock numbers exactly.")
    if len(cands) == 1:
        return SearchResult("exact", query, cands, likely=cands[0].sku_id)

    usual = [c.sku_id for c in cands if c.usually_buys]
    return SearchResult("ambiguous", query, cands, likely=usual[0] if len(usual) == 1 else None,
                        message="Several products match. Ask the retailer which one"
                                + (" - suggest the one they usually buy." if len(usual) == 1 else "."))


def alternatives(retailer_id: str, sku_id: str, store: Store | None = None, limit: int = 3) -> list[dict]:
    """In-stock substitutes: same category first, same brand preferred, closest size."""
    store = store or get_store()
    base = store.products[sku_id]
    out = []
    for p in store.products.values():
        if p["SKU_ID"] == sku_id or p["Category"] != base["Category"]:
            continue
        avail = store.available(retailer_id, p["SKU_ID"])
        if avail <= 0:
            continue
        rank = (p["Brand"] != base["Brand"], p["size_unit"] != base["size_unit"],
                abs(p["size_value"] - base["size_value"]))
        out.append((rank, {"sku_id": p["SKU_ID"], "name": p["display"], "available_units": avail,
                           "billing_price_inr": int(p["Distributor_Billing_Price_INR"])}))
    out.sort(key=lambda x: x[0])
    return [o for _, o in out[:limit]]
