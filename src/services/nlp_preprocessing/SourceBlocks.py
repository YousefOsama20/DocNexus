from typing import Any
import regex

from models.schemas.PreprocessedDocument import Block


def source_blocks(raw: str, metadata: dict[str, Any], prefix: str) -> list[Block]:
    """Align native and OCR evidence without reordering loader text."""
    blocks = []
    # Tesseract emits words in provider order. Only use positional matching
    # when the complete token sequence agrees with the loader record.
    words = metadata.get("ocr_blocks", [])
    tokens = list(regex.finditer(r"\S+", raw)) if words and not metadata.get("text_blocks") else []
    if tokens and len(tokens) == len(words) and all(
        item.get("level") == "word" and item["text"] == token[0]
        for item, token in zip(words, tokens)
    ):
        return [
            Block(block_id=str(item.get("block_id", f"{prefix}-b{i}")), block_type="word",
                  raw_text=item["text"], start=token.start(), end=token.end(), metadata=item)
            for i, (item, token) in enumerate(zip(words, tokens))
        ]
    for key in ("text_blocks", "ocr_blocks"):
        for item in metadata.get(key, []):
            text = item["text"].strip()
            if not text:
                continue
            first = raw.find(text)
            ambiguous = first < 0 or raw.find(text, first+1) >= 0
            if first < 0:
                start, end = 0, len(raw)
            else:
                start, end = first, raw.rfind(text)+len(text)
            blocks.append(Block(
                block_id=str(item.get("block_id", f"{prefix}-b{len(blocks)}")),
                block_type=item.get("type", item.get("level", "text")),
                raw_text=item["text"], start=start, end=end, ambiguous=ambiguous,
                metadata=item,
            ))
    covered = 0
    gaps = []
    for block in sorted(blocks, key=lambda b: b.start):
        if not block.ambiguous:
            if covered < block.start:
                gaps.append((covered, block.start))
            covered = max(covered, block.end)
    gaps.append((covered, len(raw)))
    for start, end in gaps:
        for m in regex.finditer(r"[^\r\n]+", raw, pos=start, endpos=end):
            if not m[0].strip():
                continue
            blocks.append(Block(
                block_id=f"{prefix}-line{m.start()}", block_type=metadata.get("type", "line"),
                raw_text=m[0], start=m.start(), end=m.end(), metadata={},
            ))
    return sorted(blocks, key=lambda b: b.start)
