from difflib import SequenceMatcher
import regex

from models.schemas.PreprocessedDocument import Block


class HeaderFooterDetector:
    """Classify recurring margin text without discarding it."""

    @staticmethod
    def apply(records: list[tuple[int, list[Block]]]) -> None:
        """Assign margin roles to edge blocks in place.

        Args:
            records: Pairs of page number and source blocks in reading order.

        Notes:
            Require at least two distinct pages. Recognize page numbers separately. Mark
            recurring short margins on at least 60 percent of pages, grouping OCR words
            by line and allowing near matches for longer strings.
        """
        pages = {n for n, _ in records}
        if len(pages) < 2:
            return
        for index, role in ((0, "header"), (-1, "footer")):
            candidates = []
            for number, blocks in records:
                if not blocks:
                    continue
                block = blocks[index]
                edge = [block]
                if block.block_type == "word":
                    layout = block.metadata.get("layout")
                    if not layout or "line_num" not in layout:
                        continue
                    edge = [b for b in blocks if all(
                        b.metadata.get("layout", {}).get(k) == layout.get(k)
                        for k in ("block_num", "par_num", "line_num")
                    )]
                key = regex.sub(r"\s+", " ", " ".join(b.raw_text for b in edge).strip().casefold())
                if regex.fullmatch(r"(?:(?:page|صفحة|الصفحة)\s*)?\d+(?:\s*(?:of|/|من)\s*\d+)?", key):
                    for part in edge:
                        part.role = "page_number"
                elif 2 <= len(key) <= 120 and len(blocks) > len(edge):
                    candidates.append((number, edge, key))
            for number, edge, key in candidates:
                hits = {n for n, _, other in candidates if key == other or
                        (len(key) >= 10 and SequenceMatcher(None, key, other).ratio() >= .92)}
                if len(hits) >= max(2, len(pages)*.6):
                    for part in edge:
                        part.role = role
