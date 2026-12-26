import re
import unicodedata

TABLE = str.maketrans("أإآٱ٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "اااا01234567890123456789")


def normalize(text: str) -> str:
    """Normalize text for rule matching and TF-IDF features.

    Args:
        text: Original document text.

    Returns:
        Lowercase NFKC text with unified alef forms, ASCII digits and collapsed
        whitespace.

    Notes:
        Remove tatweel, selected Arabic diacritics and zero-width controls.
    """
    text = unicodedata.normalize("NFKC", text).lower().translate(TABLE)
    text = re.sub(r"[\u0640\u064b-\u065f\u0670\u200b-\u200f\ufeff]", "", text)
    return " ".join(text.split())


def language(text: str) -> str:
    """Infer a language hint from Arabic characters and Latin letter runs.

    Args:
        text: Text to inspect without preprocessing.

    Returns:
        ar, en, mixed or und. English requires at least three consecutive ASCII letters.
    """
    ar = bool(re.search("[ء-ي]", text))
    en = bool(re.search("[a-zA-Z]{3,}", text))
    return "mixed" if ar and en else "ar" if ar else "en" if en else "und"
