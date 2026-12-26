import regex


class PatternDetector:
    """Find potential business values without changing the input.

    Attributes:
        rules: Case-insensitive expressions keyed by candidate type.
    """

    identifier = r"(?:\h+(?:number|no|id|رقم)\b\.?)?(?:[ #:/-]+|(?=\d))\w+(?:[-./]\w+)*"
    patterns = {
        "email": r"[\w.+-]+@[\w.-]+\.\p{L}{2,}",
        "url": r"(?:https?://|www\.)[^\s<>]+(?<![.,!?؟،؛)])",
        "phone": r"(?<![\w-])(?!(?:\d{4}-\d\d-\d\d|\d\d-\d\d-\d{4})\b)\+?\d(?:[ ().-]*\d){6,14}(?!\w)",
        "date": r"\b\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b",
        "timestamp": r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?",
        "invoice": r"\b(?:INV(?:OICE)?|فاتورة)" + identifier,
        "purchase_order": r"\b(?:PO|purchase order|أمر شراء)" + identifier,
        "sku": r"\b(?:SKU|product(?: id)?)" + identifier,
        "tracking": r"\b(?:tracking(?: number| id)?[ #:/-]*[\w-]+|1Z[A-Z0-9]{16})\b",
    }
    unit = r"(?:\p{Sc}|USD|EUR|GBP|EGP|AED|SAR|ج\.م|ريال|جنيه)"
    amount = r"[-−+]?\d+(?:[.,٬٫]\d+)*"
    patterns["currency"] = rf"[-−]?{unit}\h*{amount}|{amount}\h*{unit}"

    def __init__(self, extra: dict[str, str] | None = None) -> None:
        """Compile built-in patterns and optional overrides.

        Args:
            extra: Additional expressions keyed by type. Matching names replace built-in
                rules.

        Raises:
            regex.error: If an expression cannot be compiled.
        """
        self.rules = {k: regex.compile(v, regex.I) for k, v in (self.patterns | (extra or {})).items()}

    def detect(self, text: str) -> list[tuple[int, int, str]]:
        """Find nonempty candidate matches across all rules.

        Args:
            text: Text to scan.

        Returns:
            Sorted tuples of inclusive start, exclusive end and type. Different rules
            may overlap.

        Raises:
            TimeoutError: If a rule exceeds its two-second search budget.
        """
        return sorted((m.start(), m.end(), k) for k, rule in self.rules.items()
                      for m in rule.finditer(text, timeout=2) if m[0])
