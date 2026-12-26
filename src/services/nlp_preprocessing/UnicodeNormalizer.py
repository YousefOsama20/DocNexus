import unicodedata

from .EvidenceMapper import EvidenceMapper


class UnicodeNormalizer:
    """Normalize extended grapheme clusters while tracking source offsets.

    Attributes:
        form: Unicode normalization form applied to each cluster.
    """

    def __init__(self, form: str = "NFC") -> None:
        """Validate a Unicode normalization form.

        Args:
            form: One of NFC, NFD, NFKC or NFKD.

        Raises:
            ValueError: If the form is unsupported.
        """
        if form not in ("NFC", "NFD", "NFKC", "NFKD"):
            raise ValueError("Invalid normalization form")
        self.form = form

    def apply(self, source: EvidenceMapper) -> None:
        """Normalize grapheme clusters in place only when necessary.

        Args:
            source: Evidence mapper holding the current text.
        """
        if not unicodedata.is_normalized(self.form, source.text):
            source.edit(self.form, r"\X", lambda m: unicodedata.normalize(self.form, m[0]))
