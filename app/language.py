"""Languages: which one the retailer spoke, which one to reply in, which voice to use. All decided in code.

Line files: Hindi and English lines live in code; every other language has data/<language>_lines.json
(same keys as telugu_lines.json). A language is enabled when its file exists (config.allowed_languages).
The per-turn reply-language rules are in agent.resolve_language(); the helpers they use are here.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from app import config


@lru_cache(maxsize=None)
def bundle(language: str) -> dict | None:
    """Templates and lexicons for a language from data/<language>_lines.json, or None if there is none."""
    path = config.line_file(language)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def lines(language: str) -> dict | None:
    b = bundle(language)
    return b["lines"] if b else None


def bundles() -> dict[str, dict]:
    """Every enabled language that has a line file -> its bundle."""
    return {lang: b for lang in config.allowed_languages() if (b := bundle(lang))}


def switch_phrases(b: dict) -> list[str]:
    """"switch_phrases" or "switch_to_<language>_phrases"."""
    return [p for k, v in b.items() if (k == "switch_phrases" or k.startswith("switch_to_")) and isinstance(v, list)
            for p in v]


def safe_word(w: str) -> bool:
    """File words used in lexicons shared by all calls. Romanised words under 3 letters ("aa", "no", "na")
    collide across languages ("aa" is yes in Malayalam, "no" is nine in Assamese), so they are skipped;
    native-script words are always kept."""
    return not re.fullmatch(r"[A-Za-z' ]+", w) or len(w.strip()) >= 3


# Romanised yes/no forms of Hindi/English: never a number or a "sounds like no" nine, whatever a file says
# (Odia lists "naa" as nine-like; in a Hindi call "naa" is just "no").
_COMMON_YES_NO = {"naa", "nah", "nahi", "nahin", "haan", "han", "haa", "okay", "yes", "yeah"}


def safe_number_word(w: str) -> bool:
    return safe_word(w) and w.strip().lower() not in _COMMON_YES_NO


def marathi_bundle() -> dict:
    return bundle("Marathi")


def marathi_lines() -> dict:
    return marathi_bundle()["lines"]


def telugu_bundle() -> dict:
    return bundle("Telugu")


def telugu_lines() -> dict:
    return telugu_bundle()["lines"]


def _mr_roman_words() -> set[str]:
    b = marathi_bundle()
    if not b:
        return set()
    words = set()
    for w in [*b["yes_words"], *b["no_words"], *b["number_words"].keys()]:
        for tok in re.findall(r"[a-zA-Z]+", w.lower()):
            if tok not in HINGLISH:
                words.add(tok)
    return words | {"aahe", "mala", "tumhi", "pathva", "hava", "kitti", "marathit", "marathi"}


def _te_roman_words() -> set[str]:
    b = telugu_bundle()
    if not b:
        return set()
    words = set()
    for w in [*b["yes_words"], *b["no_words"], *b["dont_know_words"],
              *b["go_ahead_words_for_shop_check_and_permission_only"], *b["number_words"].keys()]:
        for tok in re.findall(r"[a-zA-Z]+", w.lower()):
            if tok not in HINGLISH:
                words.add(tok)
    return words | {"matladandi", "cheppandi", "telugulo", "telugu", "kaavali", "pampandi", "andi"}

_SCRIPTS = [  # (unicode range, language, languages that share the script)
    (r"[\u0900-\u097F]", "Hindi", {"Hindi", "Marathi"}),
    (r"[\u0980-\u09FF]", "Bengali", {"Bengali", "Assamese"}),
    (r"[\u0A00-\u0A7F]", "Punjabi", {"Punjabi"}),
    (r"[\u0A80-\u0AFF]", "Gujarati", {"Gujarati"}),
    (r"[\u0B00-\u0B7F]", "Odia", {"Odia"}),
    (r"[\u0B80-\u0BFF]", "Tamil", {"Tamil"}),
    (r"[\u0C00-\u0C7F]", "Telugu", {"Telugu"}),
    (r"[\u0C80-\u0CFF]", "Kannada", {"Kannada"}),
    (r"[\u0D00-\u0D7F]", "Malayalam", {"Malayalam"}),
]
INDIC = r"\u0900-\u0D7F"


_INDIC_BLOCKS = [(0x0980, 0x09FF), (0x0A00, 0x0A7F), (0x0A80, 0x0AFF), (0x0B00, 0x0B7F), (0x0B80, 0x0BFF),
                 (0x0C00, 0x0C7F), (0x0C80, 0x0CFF), (0x0D00, 0x0D7F)]


def to_devanagari(text: str) -> str:
    """Indian scripts share one parallel Unicode layout, so a Gujarati / Bengali / Telugu... letter maps to the
    Devanagari letter at the same offset: "હો બોલો" -> "हो बोलो". Used only to INTERPRET short answers
    (yes / no / go-ahead) heard in the wrong script, never to decide the language."""
    out = []
    for ch in text or "":
        c = ord(ch)
        for lo, hi in _INDIC_BLOCKS:
            if lo <= c <= hi:
                d = 0x0900 + (c - lo)
                ch = chr(d) if 0x0900 <= d <= 0x097F else ch
                break
        out.append(ch)
    return "".join(out)


def script_counts(text: str) -> dict[str, int]:
    """Letters per script: {"Latin": n, "Hindi" (= Devanagari): n, "Tamil": n, ...}; zero counts dropped."""
    t = text or ""
    out = {"Latin": len(re.findall(r"[A-Za-z]", t))}
    for pattern, lang, _ in _SCRIPTS:
        out[lang] = len(re.findall(pattern, t))
    return {k: v for k, v in out.items() if v}


def dominant_indic_script(text: str) -> str | None:
    """The Indic script with the most letters ("Hindi" means Devanagari), or None."""
    c = {k: v for k, v in script_counts(text).items() if k != "Latin"}
    return max(c, key=c.get) if c else None


_ASSAMESE_ONLY = re.compile(r"[\u09F0\u09F1]")      # ৰ ৱ: letters Assamese has and Bengali does not


def bengali_script_language(text: str, tag: str | None, current: str) -> str:
    """Bengali script is shared by Bengali and Assamese: Assamese-only letters or an as-IN tag decide."""
    on = config.allowed_languages()
    if "Assamese" in on and (_ASSAMESE_ONLY.search(text or "") or tag == "Assamese"):
        return "Assamese"
    if tag == "Bengali" or current not in ("Bengali", "Assamese"):
        return "Bengali" if "Bengali" in on else current
    return current if current in on else "Bengali"


def language_for(text: str, call_language: str = "Hindi") -> str:
    """Voice for a reply, from its SCRIPT: Telugu script -> Telugu, Tamil -> Tamil, ...; Devanagari ->
    Hindi, or Marathi if the call is in Marathi; Latin only (brand names count as Latin) -> English."""
    c = script_counts(text)
    indic = {k: v for k, v in c.items() if k != "Latin"}
    if not indic:
        return "English"
    lang = max(indic, key=indic.get)
    if lang == "Hindi" and call_language == "Marathi":
        return "Marathi"
    if lang == "Bengali" and (call_language == "Assamese" or _ASSAMESE_ONLY.search(text)):
        return "Assamese"
    return lang


# Frequent Hinglish words that are not English words.
HINGLISH = set("""hai hain nahi nahin nhi haan haa ji mujhe humko hume chahiye chaiye bhej bhejo bhejna karo kar
karna kijiye dijiye aap aapka aapke kya bhai bhaiya theek thik wala wali waala kitna kitne abhi bas aur mein
yeh ye woh wo toh hoon hu bol bolo boliye raha rahi rahe kal subah shaam baje dukan dukaan maal paisa paise
lena lelo dena achha accha acha matlab samjha samjhe pehle pichli pichhle zyada jyada thoda kam ek teen
chaar paanch das bees pachas sau le lo lijiye lijie dijie bhejiye bhejdo rakh rakho rakhiye chahie hoga
hogi tha thi gaya gayi diya liya wala nikal ruko rukiye haanji itna itni itne utna jitna milega milegi milenge
mil milta milti lunga lungi lenge lena denge doge dijiye bina sakta sakti sakte chahte chahta chahti hum ham mera
meri mere tera apna apni koi kuch sab sabhi abhi bhi hi ki ka ke ko se par aaj kal parso phir fir wapas waise
aisa aise kaisa kaise kab kyun kyon kahan yahan wahan nahi""".split())


def allowed(lang: str | None) -> str:
    """Map any language to one the prototype speaks."""
    if lang in config.allowed_languages():
        return lang
    return "Hindi" if lang == "Marathi" else "English"   # Devanagari text reads fine in Hindi


def detect(text: str, preferred: str = "Hindi", current: str | None = None) -> str:
    return allowed(_detect(text, preferred, current))


def _detect(text: str, preferred: str = "Hindi", current: str | None = None) -> str:
    """current: language of the conversation so far; kept when the text is too short to tell."""
    t = text or ""
    for pattern, lang, family in _SCRIPTS:
        if re.search(pattern, t):
            return preferred if preferred in family else lang
    words = re.findall(r"[a-zA-Z]+", t.lower())
    hits = sum(w in HINGLISH for w in words)
    if "Telugu" in config.allowed_languages() and (current == "Telugu" or preferred == "Telugu"):
        te_hits = sum(w in _te_roman_words() for w in words)
        if te_hits >= 1:
            return "Telugu"
    if not hits and len(words) <= 2:   # "ok", "yes", "Parachute": too short to tell
        return current or preferred
    return "Hindi" if hits >= 2 or (hits == 1 and len(words) <= 4) else "English"


_SCRIPT_OF = {"Hindi": "Hindi", "Marathi": "Hindi", "Bengali": "Bengali", "Assamese": "Bengali",
              "Punjabi": "Punjabi", "Gujarati": "Gujarati", "Odia": "Odia", "Tamil": "Tamil", "Telugu": "Telugu",
              "Kannada": "Kannada", "Malayalam": "Malayalam"}


def mismatch(text: str, lang: str) -> bool:
    """True if a reply is clearly in the wrong script: Indic letters in an English reply, another script
    in an Indic reply (Devanagari in a Tamil reply), or an Indic reply romanised (brand names alone do
    not count)."""
    c = script_counts(text)
    lat = c.get("Latin", 0)
    indic = sum(v for k, v in c.items() if k != "Latin")
    if lang == "English":
        return indic >= 3 and indic > 0.15 * (indic + lat)        # even "और कुछ?" is wrong in an English call
    want = _SCRIPT_OF.get(lang)
    if not want:
        return False
    own = c.get(want, 0)
    other = indic - own
    if other >= 3 and other > 0.15 * (indic + lat):
        return True
    if indic + lat < 12:
        return False
    return own < 0.35 * (indic + lat)


# Language names as STT may write them: Latin, Devanagari (incl. transliterated English such as
# "कॅन यू टॉक इन इंग्लिश") and each language's own script. No trailing boundary, so "telugulo", "मराठीत",
# "தமிழ்ல" match.
_LANG_NAMES = {
    "English": r"(?<![a-z])(?:english|inglish|angrezi|angreji)|इंग्लिश|इंगलिश|इंग्लीश|अंग्रेज़ी|अंग्रेजी|अँग्रेजी|"
               r"ఇంగ్లీష్|ఇంగ్లిష్|ஆங்கில|இங்கிலீஷ்|ಇಂಗ್ಲಿಷ್|ಇಂಗ್ಲೀಷ್|ഇംഗ്ലീഷ്|અંગ્રેજી|ઇંગ્લિશ|ইংরেজি|ইংলিশ|"
               r"ଇଂରାଜୀ|ଇଂଲିଶ|ਅੰਗਰੇਜ਼ੀ|ਅੰਗਰੇਜੀ|ਇੰਗਲਿਸ਼",
    "Hindi": r"(?<![a-z])hindi|हिंदी|हिन्दी|హిందీ|ஹிந்தி|இந்தி|ಹಿಂದಿ|ഹിന്ദി|હિન્દી|હિંદી|হিন্দি|ହିନ୍ଦୀ|ਹਿੰਦੀ",
    "Marathi": r"(?<![a-z])marathi|मराठी|మరాఠీ|மராத்தி|ಮರಾಠಿ|മറാഠി|મરાઠી|মারাঠি|ମରାଠୀ|ਮਰਾਠੀ",
    "Telugu": r"(?<![a-z])telugu|तेलुगु|तेलुगू|तेलगू|తెలుగు|தெலுங்கு|ತೆಲುಗು|തെലുങ്ക്|તેલુગુ|তেলুগু|ତେଲୁଗୁ|ਤੇਲਗੂ",
    "Tamil": r"(?<![a-z])tamil|तमिल|தமிழ்|తమిళ|ತಮಿಳು|തമിഴ്|તમિલ|তামিল|ତାମିଲ|ਤਮਿਲ",
    "Kannada": r"(?<![a-z])kannada|कन्नड़|कन्नड|ಕನ್ನಡ|కన్నడ|கன்னட|കന്നഡ|કન્નડ|কন্নড|କନ୍ନଡ|ਕੰਨੜ",
    "Malayalam": r"(?<![a-z])malayalam|मलयालम|മലയാള|మలయాళ|மலையாள|ಮಲಯಾಳ|મલયાલમ|মালয়ালম|ମାଲାୟାଲମ|ਮਲਿਆਲਮ",
    "Gujarati": r"(?<![a-z])gujarati|गुजराती|ગુજરાતી|గుజరాతీ|குஜராத்தி|ಗುಜರಾತಿ|ഗുജറാത്തി|গুজরাটি|ଗୁଜରାଟୀ|ਗੁਜਰਾਤੀ",
    "Bengali": r"(?<![a-z])(?:bengali|bangla)|बंगाली|बांग्ला|বাংলা|বাঙালি|బెంగాలీ|வங்காள|ಬಂಗಾಳಿ|ബംഗാളി|બંગાળી|ବଙ୍ଗଳା|ਬੰਗਾਲੀ",
    "Odia": r"(?<![a-z])(?:odia|oriya)|ओड़िया|ओडिया|उड़िया|ଓଡ଼ିଆ|ଓଡିଆ|ఒడియా|ஒடியா|ಒಡಿಯಾ|ഒഡിയ|ઓડિયા|ওড়িয়া|ਉੜੀਆ",
    "Assamese": r"(?<![a-z])(?:assamese|asomiya|oxomiya)|असमिया|অসমীয়া|অসমীয়া|আসামী|ਅਸਾਮੀ|అస్సామీ|அசாமி|ಅಸ್ಸಾಮಿ|അസമീസ്|આસામી|ଅସମୀୟା",
    "Punjabi": r"(?<![a-z])punjabi|पंजाबी|ਪੰਜਾਬੀ|పంజాబీ|பஞ்சாபி|ಪಂಜಾಬಿ|പഞ്ചാബി|પંજાબી|পাঞ্জাবি|ପଞ୍ଜାବୀ",
}
_NON_SPEAKABLE = {"urdu": "Urdu",
                  "उर्दू": "Urdu", "konkani": "Konkani", "कोंकणी": "Konkani"}
_SWITCH_CUE = re.compile(
    r"\b(in|mein|me|main|mai|madhe|madhye|lo|la|il|speak|talk|baat|bolo|bol|bola|boliye|bolna|karo|kijiye|please|"
    r"continue|matladandi|matladu|cheppandi|pesunga|pesu|sollunga|maatadi|matadi|samsarikku|vich|gall|"
    r"language|bhasha|aati|aata|know)\b|"
    r"इन|में|मध्ये|मधे|बात|बोल|टॉक|स्पीक|प्लीज|कीजिए|करो|लो|भाषा|आती|आता|"
    r"లో|మాట్లాడ|చెప్ప|பேசு|சொல்லு|ல்ல|ಮಾತಾಡ|ಮಾತನಾಡ|ದಲ್ಲಿ|ಹೇಳಿ|സംസാരി|ത്തിൽ|പറയ|માં|બોલો|વાત|"
    r"বলুন|বলো|কথা|য়|ରେ|କୁହ|କଥା|ਵਿੱਚ|ਬੋਲੋ|ਗੱਲ", re.I)
# "English nahi aati", "I don't speak Hindi", "इंग्लिश नहीं", "telugu raadu": not a request for that language.
_NEG_WORDS = ["नहीं", "नही", "नको", "नाही", "రాదు", "వద్దు", "தெரியாது", "வேண்டாம்", "ಬರಲ್ಲ", "ಬೇಡ", "അറിയില്ല",
              "വേണ്ട", "નથી", "না", "ନାହିଁ", "ନା", "ਨਹੀਂ"]
_NEG_AFTER = re.compile(r"^[\s,.]*(?:[^\s,.?!]+\s+){0,2}?(?:(?:nahi|nahin|nai|not|nako|raadu|radu|ledu|vaddu|"
                        r"theriyadhu|venda|beda|nathi)\b|"
                        + "|".join(rf"(?<![{INDIC}]){re.escape(w)}(?![{INDIC}])" for w in _NEG_WORDS) + ")", re.I)
_NEG_BEFORE = re.compile(r"\b(don't|dont|do not|can't|cant|cannot)\s+(\w+\s+)?$", re.I)


def requested_unsupported(text: str) -> str | None:
    """A language the prototype cannot speak (no line file, or no TTS voice such as Assamese/Urdu),
    asked for or spoken directly. Returns its name, or None."""
    t = (text or "").lower()
    enabled = set(config.allowed_languages())
    cue = _SWITCH_CUE.search(t) or len(t.split()) <= 3
    for lang, pattern in _LANG_NAMES.items():
        if lang not in enabled and cue and re.search(pattern, t, re.I):
            return lang
    for word, lang in _NON_SPEAKABLE.items():
        if word in t and cue:
            return lang
    script = dominant_indic_script(text)
    if script and script != "Hindi" and script not in enabled:
        return script
    return None


def requested_language(text: str) -> str | None:
    """An enabled language the retailer clearly asks for, in any script: "can you talk in english",
    "कॅन यू टॉक इन इंग्लिश", "इंग्लिश में बोलो", "हिंदी में बात करो", "मराठीत बोला", "telugulo matladandi",
    "தமிழ்ல பேசுங்க". The last language named without a negation wins ("Hindi mein nahi, English mein
    bolo" -> English). None if there is no request."""
    t = text or ""
    tl = t.lower()
    for lang, b in bundles().items():                     # exact phrases from each line file
        if any(p.lower() in tl for p in switch_phrases(b)):
            return lang
    if not (_SWITCH_CUE.search(t) or len(t.split()) <= 3):
        return None
    enabled = set(config.allowed_languages())
    best, best_pos = None, -1
    for lang, pattern in _LANG_NAMES.items():
        if lang not in enabled:
            continue
        for m in re.finditer(pattern, t, re.I):
            if _NEG_AFTER.search(t[m.end():]) or _NEG_BEFORE.search(t[:m.start()]):
                continue
            if m.start() > best_pos:
                best, best_pos = lang, m.start()
    return best


def reply_language(text: str, current: str, call_language: str, stt_language: str | None = None,
                   confidence: float | None = None) -> str:
    """Typed-text entry point to agent.resolve_language() (the rules live there)."""
    from app.agent import resolve_language
    return resolve_language(text, current, call_language, stt_language=stt_language, confidence=confidence)


def devanagari_language(current: str, call_language: str) -> str:
    """Hindi or Marathi for a Devanagari / Hinglish turn with no STT tag (typed text): the current one if
    the call is already in one of them, else the preferred one."""
    mr_on = "Marathi" in config.allowed_languages()
    if current in ("Hindi", "Marathi"):
        return current if (current == "Hindi" or mr_on) else "Hindi"
    if call_language == "Marathi" and mr_on:
        return "Marathi"
    return "Hindi"


_SCRIPT_NAME = {"Hindi": "Devanagari", "Marathi": "Devanagari", "Bengali": "Bengali", "Assamese": "Assamese (Bengali-Assamese)", "Punjabi": "Gurmukhi",
                "Gujarati": "Gujarati", "Odia": "Odia", "Tamil": "Tamil", "Telugu": "Telugu",
                "Kannada": "Kannada", "Malayalam": "Malayalam"}


def script_instruction(lang: str) -> str:
    if lang not in _SCRIPT_NAME:
        return ""
    return (f"Write it in {_SCRIPT_NAME[lang]} script, never romanised; keep brand names and pack sizes "
            f"in English letters (\"Saffola Gold 1 litre\").")


def reply_instruction(lang: str) -> str:
    """The per-turn tag the LLM sees."""
    return f"[retailer is speaking {lang}: reply in {lang}] {script_instruction(lang)}".strip()
