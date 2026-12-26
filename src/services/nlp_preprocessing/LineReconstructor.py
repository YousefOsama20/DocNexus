import regex

from models.schemas.PreprocessedDocument import Block
from .EvidenceMapper import EvidenceMapper


class LineReconstructor:
    """Join likely prose wraps within compatible layout regions."""

    @staticmethod
    def apply(source: EvidenceMapper, blocks: list[Block]) -> None:
        """Join likely prose wraps in place while respecting layout boundaries.

        Args:
            source: Evidence mapper holding the current text.
            blocks: Source blocks with raw offsets and optional layout metadata.

        Notes:
            Keep paragraph breaks, structured rows and ambiguous boundaries. Across
            blocks with metadata, require compatible layout and aligned bounding boxes.
        """
        def join(m: regex.Match) -> str:
            """Choose a replacement for a candidate line break.

            Args:
                m: Match covering the newline and any preceding hyphen.

            Returns:
                Original break, a space, a retained hyphen or an empty string.
            """
            left = m.string[m.string.rfind("\n", 0, m.start())+1:m.start()]
            stop = m.string.find("\n", m.end())
            right = m.string[m.end():stop if stop >= 0 else None]
            if not left or not right or regex.search(r"\t|\|| {2,}", left.lstrip() + right):
                return m[0]
            pair = source.contributors(blocks, m.start()-1, m.end()+1)
            if any(b.role or b.ambiguous or b.block_type in ("table", "heading", "cell")
                   for b in pair):
                return m[0]
            if len(pair) > 1 and any(x.metadata for x in pair):
                if len(pair) != 2:
                    return m[0]
                if all(x.block_type == "word" for x in pair):
                    layouts = [x.metadata.get("layout", {}) for x in pair]
                    if any(layouts[0].get(k) != layouts[1].get(k) for k in ("block_num", "par_num")):
                        return m[0]
                a, b = [x.metadata.get("bounding_box") for x in pair]
                if not a or not b:
                    return m[0]
                h = max(1, a[3]-a[1])
                if not (-0.3*h <= b[1]-a[3] <= h and
                        min(abs(a[0]-b[0]), abs(a[2]-b[2])) <= h):
                    return m[0]
            if m[0].startswith("\u00ad"):
                return ""
            if m[0].startswith("-"):
                if not regex.search(r"\b[a-z]{3,}$", left) or not right[0].islower():
                    return m[0]
                return "" if regex.match(r"(?:tion|ment|ness|ing|ture|cial|national|mation|uments?)\b", right) else "-"
            if len(left.split()) < 3 or not regex.search(r"[\p{Ll},،]$|(?=\p{Arabic})\p{L}$", left):
                return m[0]
            return " " if regex.match(r"[\p{Ll}]|(?=\p{Arabic})\p{L}", right) else m[0]

        source.edit("line_wrap", r"[-\u00ad]?\n(?=\S)", join)
