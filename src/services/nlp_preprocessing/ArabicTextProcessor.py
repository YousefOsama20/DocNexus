import unicodedata
import regex

from .EvidenceMapper import EvidenceMapper


class ArabicTextProcessor:
    """Process Arabic in logical order."""

    @staticmethod
    def controls(text: str) -> list[int]:
        """Locate bidirectional controls in logical text order.

        Args:
            text: Original text.

        Returns:
            Character offsets of Unicode Bidi_Control matches.
        """
        return [m.start() for m in regex.finditer(r"\p{Bidi_Control}", text)]

    @staticmethod
    def apply(source: EvidenceMapper, marks: bool = False, tatweel: bool = False) -> None:
        """Expand Arabic presentation forms and optionally remove marks in place.

        Args:
            source: Evidence mapper to update.
            marks: Whether to strip selected vowel marks and superscript alef.
            tatweel: Whether to remove tatweel.
        """
        source.edit("presentation", r"[\ufb50-\ufdff\ufe70-\ufefc]",
                    lambda m: unicodedata.normalize("NFKC", m[0]))
        if marks:
            source.edit("diacritics", r"[\u064b-\u0652\u0670]", lambda _: "")
        if tatweel:
            source.edit("tatweel", "ـ", lambda _: "")
