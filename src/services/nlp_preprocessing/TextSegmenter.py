import regex


class TextSegmenter:
    """Split prose using punctuation followed by whitespace or end of text."""

    @staticmethod
    def paragraphs(text: str) -> list[tuple[int, int]]:
        """Find paragraph extents between blank lines."""
        return [m.span() for m in regex.finditer(r"(?s)\S.*?(?=\s*\n\h*\n|\s*\Z)", text)]

    @staticmethod
    def sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
        """Preserve internal punctuation, titles and common abbreviations."""
        result = []
        for m in regex.finditer(r"""[.!?؟。]+["'”)]*(?=\s|$)""", text, pos=start, endpos=end):
            if regex.search(r"(?i)(?<!\S)(?:Mr|Mrs|Ms|Dr|Prof|Ltd|Inc|No|vs|etc|e\.g|i\.e|[A-Z]|د)\.$",
                            text[max(start, m.end()-12):m.end()]):
                continue
            result.append((start, m.end()))
            start = m.end()
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            result.append((start, end))
        return result
