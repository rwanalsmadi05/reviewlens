"""Shared helpers for the ReviewLens notebook and the Streamlit app."""
import re

LABELS = ["negative", "neutral", "positive"]

# Keyword dictionary for product aspects (matched as whole words / word starts)
ASPECTS = {
    "Battery": ["battery", "batteries", "mah", "drain", "drains", "battery life", "lasts all day"],
    "Camera": ["camera", "cameras", "photo", "photos", "picture", "pictures", "video", "videos", "selfie", "lens"],
    "Screen": ["screen", "display", "brightness", "resolution", "touchscreen", "amoled"],
    "Performance": ["performance", "slow", "slowly", "lag", "laggy", "lagging", "freeze", "freezes", "freezing", "speed", "processor", "ram", "smooth", "responsive"],
    "Price / Value": ["price", "priced", "value", "worth", "expensive", "cheap", "money", "good deal", "great deal", "affordable"],
    "Charging": ["charger", "charging", "charging port", "fast charge", "usb-c", "usb c", "wireless charging", "won't charge", "not charge", "not charging"],
    "Software": ["update", "updates", "software", "app", "apps", "bloatware", "os", "operating system", "glitch", "glitches", "bug", "bugs"],
    "Network / Carrier": ["signal", "reception", "call quality", "dropped calls", "network", "wifi", "lte", "4g", "carrier", "carriers", "unlocked", "verizon", "at&t", "t-mobile", "sprint"],
    "Build Quality": ["build quality", "well built", "cheaply made", "cracked", "cracks", "broke", "broken", "scratch", "scratches", "durable", "sturdy", "plastic", "glass", "dent", "dents"],
    "Seller / Delivery": ["seller", "shipping", "shipped", "delivery", "delivered", "package", "arrived", "refurbished", "return", "refund"],
}
_ASPECT_RE = {a: re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b", re.I) for a, kws in ASPECTS.items()}

_CONTRACTIONS = [("won't", "will not"), ("can't", "can not"), ("n't", " not"), ("'re", " are"),
                 ("'ll", " will"), ("'ve", " have"), ("'m", " am"), ("'d", " would")]


def light_clean(text) -> str:
    """Remove html, links and extra spaces. Used for the transformer and for display."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text) -> str:
    """Input for the TF-IDF model: lowercase and expand contractions so negations stay ("don't" -> "do not")."""
    text = light_clean(text).lower().replace("’", "'")
    for k, v in _CONTRACTIONS:
        text = text.replace(k, v)
    return text


def rating_to_label(r) -> str:
    return "negative" if r <= 2 else "neutral" if r == 3 else "positive"


def split_sentences(text: str):
    # sentence ends, plus clause breaks such as ", but" / "however" / ";" so mixed opinions are separated
    parts = re.split(r"(?<=[.!?])\s+|\n+|(?<=[.!?])(?=[A-Z])|,?\s+\bbut\b\s+|;\s*|,?\s+\bhowever\b,?\s+",
                     light_clean(text), flags=re.I)
    return [p.strip() for p in parts if len(p.split()) >= 3]


def find_aspects(sentence: str):
    return [a for a, rx in _ASPECT_RE.items() if rx.search(sentence)]


def phone_series(title) -> str:
    t = str(title).lower()
    if re.search(r"galaxy\s*note|\bnote\s*\d", t):
        return "Galaxy Note"
    if re.search(r"galaxy\s*s\s?\d|\bs\d{1,2}\b", t):
        return "Galaxy S"
    if re.search(r"galaxy\s*a\s?\d|\ba\d{1,2}\b", t):
        return "Galaxy A"
    if re.search(r"galaxy\s*j\s?\d|\bj\d\b", t):
        return "Galaxy J"
    if "galaxy" in t:
        return "Other Galaxy"
    return "Other"
