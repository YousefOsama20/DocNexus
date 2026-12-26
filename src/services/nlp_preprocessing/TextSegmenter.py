import regex


class TextSegmenter:
    """Split prose using punctuation followed by whitespace or end of text."""

    @staticmethod
    def paragraphs(text: str) -> list[tuple[int, int]]:
        """Locate paragraphs separated by blank lines.

        Args:
            text: Text to segment.

        Returns:
            Half-open character intervals excluding surrounding whitespace.
        """
        return [m.span() for m in regex.finditer(r"(?s)\S.*?(?=\s*\n\h*\n|\s*\Z)", text)]

    @staticmethod
    def sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
        """Split a paragraph into sentences while preserving common abbreviations.

        Args:
            text: Complete normalized text.
            start: Inclusive paragraph start.
            end: Exclusive paragraph end.

        Returns:
            Half-open sentence intervals including terminal punctuation and closing
            quotes.
        """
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
