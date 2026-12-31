from typing import Any

from pydantic import BaseModel, Field

from models.enums.DocumentKind import DocumentKind


class Language(BaseModel):
    """Record language and script detection results.

    Attributes:
        code: Language code or und for undetermined text.
        scores: Detection scores indexed by language.
        scripts: Observed writing systems.
    """

    code: str = "und"
    scores: dict[str, float] = Field(default_factory=dict)
    scripts: list[str] = Field(default_factory=list)


class Block(BaseModel):
    """Associate source evidence with a raw text interval.

    Attributes:
        block_id: Identifier referenced by spans.
        block_type: Source block category.
        raw_text: Original block content.
        start: Inclusive raw offset.
        end: Exclusive raw offset.
        ambiguous: Whether the source location is uncertain.
        metadata: Original block metadata.
        language: Block-level language detection.
        role: Optional structural role.
    """

    block_id: str
    block_type: str
    raw_text: str
    start: int
    end: int
    ambiguous: bool = False
    metadata: dict[str, Any]
    language: Language = Field(default_factory=Language)
    role: str | None = None


class Mapping(BaseModel):
    """Link a normalized interval to its original text.

    Attributes:
        start: Inclusive normalized offset.
        end: Exclusive normalized offset.
        raw_start: Inclusive raw offset.
        raw_end: Exclusive raw offset.
        ambiguous: Whether the entire raw interval is needed to trace a partial match.
    """

    start: int
    end: int
    raw_start: int
    raw_end: int
    ambiguous: bool


class Span(BaseModel):
    """Locate a segment or candidate value in normalized text.

    Attributes:
        id: Span identifier.
        type: Segment or candidate category.
        value: Matched text.
        start: Inclusive normalized offset.
        end: Exclusive normalized offset.
        block_ids: Supporting source blocks.
        paragraph_id: Enclosing paragraph identifier when assigned.
    """

    id: str
    type: str
    value: str
    start: int
    end: int
    block_ids: list[str]
    paragraph_id: str | None = None


class Page(BaseModel):
    """Store one loader record and its derived annotations.

    Attributes:
        page_number: Source page number, potentially shared by multiple records.
        raw_text: Unmodified loader text.
        normalized_text: Text after enabled transformations.
        metadata: Source record metadata.
        blocks: Evidence blocks.
        language: Page-level language detection.
        operations: Applied transformations.
        mappings: Ordered normalized-to-raw intervals.
        bidi_controls: Raw offsets of bidirectional controls.
        paragraphs: Paragraph spans.
        sentences: Sentence spans.
        patterns: Candidate value spans.
    """

    page_number: int
    raw_text: str
    normalized_text: str
    metadata: dict[str, Any]
    blocks: list[Block]
    language: Language
    operations: list[str]
    mappings: list[Mapping]
    bidi_controls: list[int]
    paragraphs: list[Span] = Field(default_factory=list)
    sentences: list[Span] = Field(default_factory=list)
    patterns: list[Span] = Field(default_factory=list)

    def trace(self, start: int, end: int) -> list[Mapping]:
        """Trace a nonempty normalized interval to the original page.

        Args:
            start: Inclusive character offset.
            end: Exclusive character offset within the normalized text.

        Returns:
            Overlapping mappings clipped to the requested range.

        Raises:
            ValueError: If the interval is empty, reversed or outside the text.

        Notes:
            For ambiguous mappings, retain the entire raw range. For exact mappings,
            shift both raw boundaries by the corresponding normalized offsets.

        Examples:
            matches = page.trace(span.start, span.end)
            evidence = [page.raw_text[m.raw_start:m.raw_end] for m in matches]
        """
        if not 0 <= start < end <= len(self.normalized_text):
            raise ValueError("Invalid normalized interval")
        result = []
        for m in self.mappings:
            if m.start >= end:
                break
            if m.end <= start:
                continue
            left, right = max(start, m.start), min(end, m.end)
            result.append(Mapping(
                start=left, end=right, ambiguous=m.ambiguous,
                raw_start=m.raw_start if m.ambiguous else m.raw_start + left - m.start,
                raw_end=m.raw_end if m.ambiguous else m.raw_end - (m.end - right),
            ))
        return result


class PreprocessedDocument(BaseModel):
    """Group ordered loader records under one source identifier.

    Attributes:
        document_id: Document identifier.
        document_type: Caller-selected type, defaulting to a general document.
        language: Document-level language detection.
        pages: Annotated records in loader order.
    """

    document_id: str
    language: Language
    pages: list[Page]
    document_type: DocumentKind = DocumentKind.DOCUMENT
