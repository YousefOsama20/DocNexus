from .EvidenceMapper import EvidenceMapper


class DigitNormalizer:
    """Convert only the two Arabic decimal digit ranges."""

    @staticmethod
    def apply(source: EvidenceMapper) -> None:
        """Convert Arabic-Indic and Eastern Arabic-Indic digits to ASCII in place.

        Args:
            source: Evidence mapper whose digit offsets are preserved.
        """
        source.edit("digits", r"[٠-٩۰-۹]", lambda m: str(int(m[0])))
