from bisect import bisect_left, bisect_right
from operator import attrgetter

from models.schemas.BoundingBox import BoundingBox
from models.schemas.Layout import LayoutBlock, LayoutDocument, LayoutPage
from models.schemas.PreprocessedDocument import Block, Page, PreprocessedDocument


def _validate_mappings(page: Page) -> None:
    """Check the ordering required to look up raw intervals by binary search.

    Args:
        page: Phase 2 record with ordered mappings, including deleted spans.

    Raises:
        ValueError: If the mappings are incomplete, inconsistent or out of bounds.
    """
    raw_length = len(page.raw_text)
    normalized_length = len(page.normalized_text)
    previous_start = previous_end = normalized_end = 0
    for mapping in page.mappings:
        # An expansion can repeat an origin. Deleted characters still occupy
        # a raw interval, so both sequences must cover the record without gaps.
        raw_start, raw_end = mapping.raw_start, mapping.raw_end
        if not (
            previous_start <= raw_start <= previous_end <= raw_end <= raw_length
            and raw_start < raw_end
            and normalized_end == mapping.start <= mapping.end <= normalized_length
        ):
            raise ValueError("Invalid layout source mapping order or bounds")
        if not mapping.ambiguous and (
            mapping.raw_end - mapping.raw_start != mapping.end - mapping.start
        ):
            raise ValueError("Exact source mapping must preserve length")
        previous_start, previous_end = raw_start, raw_end
        normalized_end = mapping.end
    if previous_end != raw_length or normalized_end != normalized_length:
        raise ValueError("Incomplete layout source mappings")


def _normalized_range(page: Page, block: Block) -> tuple[int | None, int | None, bool]:
    """Project a block's raw interval onto normalized text.

    Args:
        page: Record with verified source mappings.
        block: Source evidence in the record.

    Returns:
        Half-open normalized bounds and edit ambiguity. Preserve the full extent
        of ambiguous edits, including expansions and zero-length deletions.

    Raises:
        ValueError: If the block falls outside the record or contradicts its text.
    """
    if not 0 <= block.start <= block.end <= len(page.raw_text):
        raise ValueError("Block outside raw text")
    if not block.ambiguous:
        # Phase 2 locates trimmed PDF/OCR text but keeps provider whitespace.
        raw = page.raw_text[block.start : block.end]
        if raw != block.raw_text and raw != block.raw_text.strip():
            raise ValueError("Block text disagrees with its source interval")
    if not page.mappings or block.start == block.end:
        return None, None, True

    runs = page.mappings
    first = bisect_right(runs, block.start, key=attrgetter("raw_end"))
    stop = bisect_left(runs, block.end, key=attrgetter("raw_start"))
    left, right = runs[first], runs[stop - 1]
    start = left.start if left.ambiguous else left.start + block.start - left.raw_start
    end = right.end if right.ambiguous else right.end - (right.raw_end - block.end)
    return start, end, any(runs[i].ambiguous for i in range(first, stop))


def _layout_block(page: Page, block: Block, warnings: set[str]) -> LayoutBlock:
    """Copy text, polygon, style and structural evidence without re-running OCR.

    Args:
        page: Source record.
        block: Phase 2 block, possibly without geometry.
        warnings: Record-level limitations to update.

    Returns:
        Isolated layout evidence with references to both text representations.

    Raises:
        ValueError: If the block has an invalid source interval.
    """
    start, end, ambiguous = _normalized_range(page, block)
    metadata = block.metadata
    polygon = metadata.get("polygon")
    box = metadata.get("bounding_box")
    bbox = None
    try:
        if box is not None:
            bbox = BoundingBox.model_validate(box)
        elif polygon is not None:
            bbox = BoundingBox.from_polygon(polygon)
    except (TypeError, ValueError):
        warnings.add("invalid_block_geometry")
    if bbox is None:
        warnings.add("missing_block_geometry")
    if polygon is not None or "level" in metadata:
        source = "ocr"
    elif box is not None:
        source = "native"
    else:
        source = "structural"
    return LayoutBlock(
        **block.model_dump(),
        source=source,
        bbox=bbox,
        normalized_start=start,
        normalized_end=end,
        normalization_ambiguous=ambiguous,
    )


def _dimensions(
    metadata: dict, warnings: set[str]
) -> tuple[float | None, float | None]:
    """Resolve dimensions in the same frame as Phase 2 boxes.

    Args:
        metadata: Parser metadata including display dimensions where available.
        warnings: Record-level limitations to update.

    Returns:
        Source width and height, or two absent dimensions for unknown frames.
    """
    width, height = metadata.get("width"), metadata.get("height")
    if metadata.get("format") == "pdf":
        if "source_width" in metadata and "source_height" in metadata:
            width, height = metadata["source_width"], metadata["source_height"]
        elif metadata.get("rotation") in (90, 270):
            width, height = height, width
        elif metadata.get("rotation") is None and width != height:
            # Historical jobs stored display dimensions without the rotation.
            warnings.add("pdf_rotation_unknown")
            return None, None
    if width is None or height is None:
        warnings.add("missing_page_dimensions")
        return None, None
    return width, height


def _prepare_page(page: Page, index: int, document_id: str) -> LayoutPage:
    """Adapt one record while retaining its logical and physical identity.

    Args:
        page: Source record.
        index: Zero-based position within the complete document.
        document_id: Fallback identifier for a standalone file.

    Returns:
        A page ready for a layout provider, including any evidence limitations.

    Raises:
        ValueError: If the source mappings, identifiers or dimensions are invalid.
    """
    metadata = page.metadata
    warnings = set()
    if page.mappings:
        _validate_mappings(page)
    elif page.raw_text or page.normalized_text:
        warnings.add("missing_text_mappings")
    width, height = _dimensions(metadata, warnings)
    space = metadata.get("coordinate_space")
    if metadata.get("format") == "pdf":
        space = space or "unrotated_pdf_points"
    blocks = [_layout_block(page, block, warnings) for block in page.blocks]
    images = []
    for box in metadata.get("image_boxes", []):
        try:
            images.append(BoundingBox.model_validate(box))
        except ValueError:
            warnings.add("invalid_image_geometry")
    return LayoutPage(
        record_index=index,
        page_number=page.page_number,
        source_document_id=metadata.get("document_id", document_id),
        format=metadata.get("format"),
        sheet_name=metadata.get("sheet_name"),
        slide_number=metadata.get("slide_number"),
        language=page.language.code,
        coordinate_space=space,
        width=width,
        height=height,
        rotation=metadata.get("rotation"),
        ocr_provider=metadata.get("ocr_provider"),
        needs_ocr_review=metadata.get("needs_ocr_review", False),
        blocks=blocks,
        tables=metadata.get("extracted_tables", []),
        image_boxes=images,
        warnings=sorted(warnings),
    )


def prepare_layout(document: PreprocessedDocument) -> LayoutDocument:
    """Prepare a complete preprocessing result for layout providers.

    Args:
        document: Phase 2 document, including a completed job's result.document.

    Returns:
        A layout document in loader order, with page-local evidence references.

    Raises:
        ValueError: If source references are invalid.

    Examples:
        layout = prepare_layout(job.result.document)
        source_page = job.result.document.pages[layout.pages[0].record_index]
    """
    return LayoutDocument(
        document_id=document.document_id,
        language=document.language.code,
        document_type=document.document_type,
        pages=[
            _prepare_page(page, i, document.document_id)
            for i, page in enumerate(document.pages)
        ],
    )
