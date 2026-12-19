from .EvidenceMapper import EvidenceMapper


class DigitNormalizer:
    """Convert only the two Arabic decimal digit ranges."""

    @staticmethod
    def apply(source: EvidenceMapper) -> None:
        """Leave signs, punctuation and units intact."""
        source.edit("digits", r"[٠-٩۰-۹]", lambda m: str(int(m[0])))
