import unicodedata
import regex

from .EvidenceMapper import EvidenceMapper


class ArabicTextProcessor:
    """Process Arabic in logical order."""

    @staticmethod
    def controls(text: str) -> list[int]:
        """Locate directional controls in raw text."""
        return [m.start() for m in regex.finditer(r"\p{Bidi_Control}", text)]

    @staticmethod
    def apply(source: EvidenceMapper, marks: bool = False, tatweel: bool = False) -> None:
        """Expand presentation glyphs and optionally remove decoration."""
        source.edit("presentation", r"[\ufb50-\ufdff\ufe70-\ufefc]",
                    lambda m: unicodedata.normalize("NFKC", m[0]))
        if marks:
            source.edit("diacritics", r"[\u064b-\u0652\u0670]", lambda _: "")
        if tatweel:
            source.edit("tatweel", "ـ", lambda _: "")
