from typing import Any
import regex

from models.schemas.PreprocessedDocument import Block


def tabular_source_blocks(raw, metadata, prefix):
    """Align table cells to the exact parser rendering.

    Args:
        raw: Original record text.
        metadata: Format, record type and row data.
        prefix: Record prefix for generated cell IDs.

    Returns:
        Nonempty cell blocks if the full rendering matches, otherwise an empty list.

    Raises:
        KeyError: If an XLSX cell lacks its coordinate or value.
    """
    kind = metadata.get("format")
    if kind not in {"xlsx", "xls", "csv"} and metadata.get("type") != "table":
        return []
    rows = metadata.get("rows")
    if rows is None:
        return []
    blocks = []
    position = 0
    rendered_rows = []
    for row_index, row in enumerate(rows):
        rendered_cells = []
        for column_index, cell in enumerate(row):
            if kind == "xlsx":
                text = f"{cell['coordinate']}: {cell['value']}"
                location = dict(cell)
            else:
                text = str(cell)
                location = {"row": row_index, "column": column_index}
            rendered_cells.append(text)
            if text:
                blocks.append(Block(
                    block_id=f"{prefix}-cell{row_index}-{column_index}",
                    block_type="cell", raw_text=text, start=position, end=position + len(text),
                    metadata=location,
                ))
            position += len(text) + 3
        rendered_rows.append(" | ".join(rendered_cells))
        position += 1 - (3 if row else 0)
    # Only expose precise offsets when the complete parser rendering agrees.
    return blocks if "\n".join(rendered_rows) == raw else []


def source_blocks(raw: str, metadata: dict[str, Any], prefix: str) -> list[Block]:
    """Align native text, OCR evidence or table cells to the loader text.

    Args:
        raw: Original record text.
        metadata: Parser metadata with optional rows and recognition blocks.
        prefix: Record prefix for generated block IDs.

    Returns:
        Blocks sorted by raw offset, with line blocks covering gaps in exact evidence.

    Raises:
        KeyError: If a source block lacks text or an XLSX cell lacks required fields.

    Notes:
        Use positional word matches only when the complete OCR token sequence agrees.
        Mark repeated text as ambiguous across all occurrences and unmatched text across
        the full record.
    """
    blocks = tabular_source_blocks(raw, metadata, prefix)
    if blocks:
        return blocks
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
                raw_text=m[0], start=m.start(), end=m.end(),
                metadata={key: metadata[key] for key in (
                    "source", "format", "page_number", "slide_number", "sheet_name", "index",
                ) if key in metadata},
            ))
    return sorted(blocks, key=lambda b: b.start)
