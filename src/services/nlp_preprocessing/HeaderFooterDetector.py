from difflib import SequenceMatcher
import regex

from models.schemas.PreprocessedDocument import Block


class HeaderFooterDetector:
    """Classify recurring margin text without discarding it."""

    @staticmethod
    def apply(records: list[tuple[int, list[Block]]]) -> None:
        """Compare short edge blocks on distinct numbered pages."""
        pages = {n for n, _ in records}
        if len(pages) < 2:
            return
        for index, role in ((0, "header"), (-1, "footer")):
            candidates = []
            for number, blocks in records:
                if not blocks:
                    continue
                block = blocks[index]
                key = regex.sub(r"\s+", " ", block.raw_text.strip().casefold())
                if regex.fullmatch(r"(?:(?:page|صفحة|الصفحة)\s*)?\d+(?:\s*(?:of|/|من)\s*\d+)?", key):
                    block.role = "page_number"
                elif 2 <= len(key) <= 120 and len(blocks) > 1:
                    candidates.append((number, block, key))
            for number, block, key in candidates:
                hits = {n for n, _, other in candidates if key == other or
                        (len(key) >= 10 and SequenceMatcher(None, key, other).ratio() >= .92)}
                if len(hits) >= max(2, len(pages)*.6):
                    block.role = role
