import unicodedata

from .EvidenceMapper import EvidenceMapper


class UnicodeNormalizer:
    """Normalize extended graphemes while preserving their provenance."""

    def __init__(self, form: str = "NFC") -> None:
        """Validate the requested Unicode form."""
        if form not in ("NFC", "NFD", "NFKC", "NFKD"):
            raise ValueError("Invalid normalization form")
        self.form = form

    def apply(self, source: EvidenceMapper) -> None:
        """Normalize only when the input requires it."""
        if not unicodedata.is_normalized(self.form, source.text):
            source.edit(self.form, r"\X", lambda m: unicodedata.normalize(self.form, m[0]))
