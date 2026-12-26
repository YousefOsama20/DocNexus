from collections.abc import Callable
import regex

from models.schemas.PreprocessedDocument import Block, Mapping


class EvidenceMapper:
    """Compose local edits against original character intervals."""

    def __init__(self, text: str) -> None:
        """Initialize identity evidence for a single record."""
        if not isinstance(text, str):
            raise TypeError("Expected text")
        self.text = text
        self.raw_length = len(text)
        self.origins = [(i, i + 1, False) for i in range(len(text))]
        self.operations: list[str] = []

    def edit(self, name: str, pattern: str, transform: Callable[[regex.Match], str]) -> None:
        """Apply nonoverlapping replacements without diffing repeated strings."""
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
        """Compress contiguous exact runs and retain deleted intervals."""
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
        """Resolve overlapping evidence from the current block values."""
        if not 0 <= start < end <= len(self.origins):
            raise ValueError("Invalid normalized interval")
        a, b = self.origins[start][0], self.origins[end - 1][1]
        return sorted(
            (block for block in blocks if block.start < b and block.end > a
             and block.start < block.end),
            key=lambda block: block.start,
        )

    def references(self, blocks: list[Block], start: int, end: int) -> list[str]:
        """Resolve all contributing blocks including uncertain candidates."""
        return [x.block_id for x in self.contributors(blocks, start, end)]
