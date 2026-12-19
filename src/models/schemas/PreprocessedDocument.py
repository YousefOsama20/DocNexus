from typing import Any

from pydantic import BaseModel, Field


class Language(BaseModel):
    """Report detected languages and scripts independently."""

    code: str = "und"
    scores: dict[str, float] = Field(default_factory=dict)
    scripts: list[str] = Field(default_factory=list)


class Block(BaseModel):
    """Retain provider evidence and its page-relative raw extent."""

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
    """Map a normalized range to raw page offsets."""

    start: int
    end: int
    raw_start: int
    raw_end: int
    ambiguous: bool


class Span(BaseModel):
    """Locate a segment or unverified candidate on a page."""

    id: str
    type: str
    value: str
    start: int
    end: int
    block_ids: list[str]
    paragraph_id: str | None = None


class Page(BaseModel):
    """Store one loader record and its derived annotations."""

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
        """Return clipped evidence for a nonempty normalized interval."""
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
    """Group ordered records under their source identifier."""

    document_id: str
    language: Language
    pages: list[Page]
