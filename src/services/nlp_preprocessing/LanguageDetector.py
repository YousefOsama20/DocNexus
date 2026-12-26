from functools import lru_cache

import regex
from langdetect.detector_factory import DetectorFactory, PROFILES_DIRECTORY
from langdetect.lang_detect_exception import LangDetectException

from models.schemas.PreprocessedDocument import Language


@lru_cache(maxsize=1)
def language_profiles() -> DetectorFactory:
    """Cache the bundled language profiles with a deterministic seed.

    Returns:
        Detector factory seeded with zero.

    Raises:
        LangDetectException: If the profiles cannot be loaded.
    """
    factory = DetectorFactory()
    factory.load_profile(PROFILES_DIRECTORY)
    factory.seed = 0
    return factory


class LanguageDetector:
    """Combine vocabulary matches and script-specific language profiles.

    Attributes:
        threshold: Minimum score for accepting a language.
        words: Vocabulary sets by language code.
        script_patterns: Compiled Unicode script matchers.
    """

    vocabulary = {
        "en": "the and is are this that for to of in on with a an from not paid payment status invoice total amount balance due order number date price tax customer address hello world english document text please purchase receipt bank account business",
        "ar": "هذا هذه في من على إلى عن مع هو هي و لا لم غير تم دفع الدفع مدفوع فاتورة الفاتورة رقم المبلغ مبلغ إجمالي الإجمالي تاريخ طلب السعر ضريبة مستند النص باللغة العربية مرحبا بالعالم السلام عليكم",
        "fr": "le la les des une un et est pour dans avec bonjour monde facture paiement montant du merci",
        "es": "el los las una es para con hola mundo factura pago importe gracias",
        "de": "der die das ein und ist für mit hallo welt rechnung zahlung betrag danke",
    }
    scripts = ("Arabic", "Latin", "Cyrillic", "Greek", "Han", "Hebrew", "Devanagari",
               "Hiragana", "Katakana", "Hangul", "Thai", "Armenian", "Bengali")
    words = {key: set(value.split()) for key, value in vocabulary.items()}
    script_patterns = {s: regex.compile(rf"\p{{sc={s}}}+") for s in scripts}

    def __init__(self, threshold: float = .7) -> None:
        """Set the minimum accepted language score.

        Args:
            threshold: Inclusive cutoff between zero and one.

        Raises:
            ValueError: If the cutoff is outside the unit interval.
        """
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        self.threshold = threshold

    def detect(self, text: str) -> Language:
        """Score languages and identify writing systems independently.

        Args:
            text: Text to inspect in logical order.

        Returns:
            Language code, per-language scores and observed scripts.

        Notes:
            Combine vocabulary hits with the strongest profile match for each
            sufficiently long script sample. Report mul for multiple accepted languages
            and und for none. Skip profile predictions that fail.
        """
        words = regex.findall(r"\p{L}+", regex.sub(r"\p{M}|ـ", "", text.casefold()))
        tokens = set(words)
        letters = "".join(tokens)
        scripts = [s for s, pattern in self.script_patterns.items() if pattern.search(letters)]
        scores = {}
        for code, vocabulary in self.words.items():
            hits = vocabulary & tokens
            if hits and (len(hits) > 1 or max(map(len, hits)) >= 3):
                scores[code] = min(.99, .55 + .18 * len(hits) + .08 * (max(map(len, hits)) >= 5))
        for script in scripts:
            sample = " ".join(self.script_patterns[script].findall(" ".join(words[:2000]))[:500])
            if len(sample) < 24 or (len(sample.split()) < 3 and script in ("Latin", "Arabic")):
                continue
            detector = language_profiles().create()
            detector.append(sample)
            try:
                predictions = detector.get_probabilities()
            except LangDetectException:
                continue
            if predictions:
                top = predictions[0]
                scores[top.lang] = max(scores.get(top.lang, 0), top.prob)
        accepted = [c for c, score in scores.items() if score >= self.threshold]
        code = "mul" if len(accepted) > 1 else next(iter(accepted), "und")
        return Language(code=code, scores=scores, scripts=scripts)
