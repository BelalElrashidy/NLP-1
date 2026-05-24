"""Arabic text normalization shared across eval scripts."""
import re
import unicodedata

_DIACRITICS = re.compile(r"[ً-ْٰـ]")
_TATWEEL = "ـ"
_PUNCT = re.compile(r"[^\w\s؀-ۿ]", re.UNICODE)


def normalize(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _DIACRITICS.sub("", t)
    t = t.replace(_TATWEEL, "")
    # Alef forms → bare alef
    t = re.sub(r"[إأآا]", "ا", t)
    t = t.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    t = t.replace("ة", "ه")
    t = _PUNCT.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokenize(text: str) -> list[str]:
    return normalize(text).split()
