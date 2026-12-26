from collections.abc import Callable
import regex

from models.schemas.PreprocessedDocument import Block, Mapping


class EvidenceMapper:
    """Track original character intervals through successive edits.

    Attributes:
        text: Current text after all edits.
        raw_length: Original character count.
        origins: Raw start, end and ambiguity for each current character.
        operations: Names of edits that changed the text.
    """

    def __init__(self, text: str) -> None:
        """Initialize one-to-one character mappings for a record.

        Args:
            text: Original unmodified text.

        Raises:
            TypeError: If the input is not a string.
        """
        if not isinstance(text, str):
            raise TypeError("Expected text")
        self.text = text
        self.raw_length = len(text)
        self.origins = [(i, i + 1, False) for i in range(len(text))]
        self.operations: list[str] = []

    def edit(self, name: str, pattern: str, transform: Callable[[regex.Match], str]) -> None:
        """Apply nonoverlapping substitutions to the text and its origins.

        Args:
            name: Operation name recorded when text changes.
            pattern: Regular expression matching nonempty ranges.
            transform: Callback returning replacement text for each match.

        Raises:
            regex.error: If the expression is invalid.
            IndexError: If a changed empty match has no source character.

        Notes:
            Preserve individual origins for equal-length digit conversions. For other
            replacements, associate every new character with the full affected interval
            and mark it ambiguous.

        Examples:
            mapper = EvidenceMapper("Total ١٢")
            mapper.edit("digits", r"[٠-٩]", lambda m: str(int(m[0])))
            assert mapper.text == "Total 12"
        """
        pieces, origins = [], []
        pos = 0
        for match in regex.finditer(pattern, self.text):
            value = transform(match)
            if value == match[0]:
                continue
            a, b = match.span()
            pieces.extend((self.text[pos:a], value))
            origins.extend(self.origins[pos:a])
            if len(value) == b - a and name == "digits":
                origins.extend(self.origins[a:b])
            else:
                origins.extend([(self.origins[a][0], self.origins[b-1][1], True)] * len(value))
            pos = b
        if pos:
            self.operations.append(name)
            self.text = "".join(pieces) + self.text[pos:]
            origins.extend(self.origins[pos:])
            self.origins = origins

    def mappings(self) -> list[Mapping]:
        """Compress adjacent exact origins into runs.

        Returns:
            Ordered mappings with zero-width normalized intervals for deleted source
            text.
        """
        runs: list[Mapping] = []
        cursor = 0
        for i, (a, b, uncertain) in enumerate(self.origins):
            if a > cursor:
                runs.append(Mapping(start=i, end=i, raw_start=cursor, raw_end=a, ambiguous=True))
            if runs and not uncertain and not runs[-1].ambiguous and cursor == a:
                runs[-1].end = i + 1
                runs[-1].raw_end = b
            else:
                runs.append(Mapping(start=i, end=i+1, raw_start=a, raw_end=b, ambiguous=uncertain))
            cursor = b
        if cursor < self.raw_length:
            runs.append(Mapping(start=len(self.text), end=len(self.text), raw_start=cursor,
                                raw_end=self.raw_length, ambiguous=True))
        return runs

    def contributors(self, blocks: list[Block], start: int, end: int) -> list[Block]:
        """Find source blocks that overlap a normalized interval.

        Args:
            blocks: Current blocks with raw offsets.
            start: Inclusive normalized start.
            end: Exclusive normalized end.

        Returns:
            Nonempty overlapping blocks sorted by raw start.

        Raises:
            ValueError: If the interval is empty, reversed or outside the text.
        """
        if not 0 <= start < end <= len(self.origins):
            raise ValueError("Invalid normalized interval")
        a, b = self.origins[start][0], self.origins[end - 1][1]
        return sorted(
            (block for block in blocks if block.start < b and block.end > a
             and block.start < block.end),
            key=lambda block: block.start,
        )

    def references(self, blocks: list[Block], start: int, end: int) -> list[str]:
        """Resolve source identifiers for a normalized interval.

        Args:
            blocks: Evidence blocks, including ambiguous candidates.
            start: Inclusive normalized start.
            end: Exclusive normalized end.

        Returns:
            Block IDs in source offset order.

        Raises:
            ValueError: If the interval is empty, reversed or outside the text.
        """
        return [x.block_id for x in self.contributors(blocks, start, end)]
