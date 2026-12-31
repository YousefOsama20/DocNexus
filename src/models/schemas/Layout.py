from typing import Literal

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from models.enums.DocumentKind import DocumentKind

from .BoundingBox import BoundingBox, Point
from .ExtractedTable import ExtractedTable
from .PreprocessedDocument import Block


class LayoutBlock(Block):
    """Extend a Phase 2 block with source geometry and normalized text offsets.

    Attributes:
        bbox: Original bounds in the page's source units.
        normalized_bbox: Visible extent scaled to 0–1000 on each axis.
        normalized_start: Inclusive offset into the record's normalized text.
        normalized_end: Exclusive offset, equal to the start for a full deletion.
        normalization_ambiguous: Whether any overlapping edit has ambiguous origins.
        source: Recognition, native PDF text or structural loader evidence.
    """

    bbox: BoundingBox | None = None
    normalized_bbox: BoundingBox | None = None
    normalized_start: int | None = Field(default=None, ge=0)
    normalized_end: int | None = Field(default=None, ge=0)
    normalization_ambiguous: bool = False
    source: Literal["ocr", "native", "structural"]


class LayoutRegion(BaseModel):
    """Describe a page region in source coordinates.

    Attributes:
        id: Region identifier unique within this loader record.
        type: Structural category.
        block_ids: References to this record's blocks in proposed reading order.
        bbox: Original bounds, optional for structural evidence.
        polygon: Original vertices when a detector supplied a polygon.
        normalized_bbox: Visible extent computed by the containing page.
        provider: Detector name or versioned identifier.
        confidence: Detector confidence when available.
        reading_order: Zero-based position when known.
    """

    id: str = Field(min_length=1)
    type: Literal[
        "title",
        "header",
        "footer",
        "paragraph",
        "table",
        "image",
        "form",
        "key_value",
        "column",
        "unknown",
    ]
    block_ids: list[str] = Field(default_factory=list)
    bbox: BoundingBox | None = None
    polygon: list[Point] | None = None
    normalized_bbox: BoundingBox | None = None
    provider: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)
    reading_order: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        """Validate geometry and references before page-level association.

        Returns:
            A region with bounds derived from its vertices when supplied.

        Raises:
            ValueError: If evidence is missing, repeated or contradictory.
        """
        if self.polygon is not None:
            bounds = BoundingBox.from_polygon(self.polygon)
            if self.bbox is not None and self.bbox != bounds:
                raise ValueError("Region bounds disagree with its polygon")
            self.bbox = bounds
        if self.bbox is None and not self.block_ids:
            raise ValueError("Region requires geometry or source blocks")
        if len(set(self.block_ids)) != len(self.block_ids):
            raise ValueError("Duplicate block reference in region")
        return self


class LayoutRelationship(BaseModel):
    """Link candidate key and value block IDs within one loader record."""

    source: str
    target: str
    type: Literal["candidate_key_value"] = "candidate_key_value"
    provider: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)


class LayoutPage(BaseModel):
    """Group evidence and predictions for one Phase 2 loader record.

    Attributes:
        record_index: Zero-based position within the source document.
        page_number: Original page number, possibly shared with other records.
        source_document_id: Logical document or attachment identifier.
        width: Page width in source units when known.
        height: Page height in source units when known.
        rotation: PDF display rotation in clockwise degrees when recorded.
        coordinate_space: Units and axes of all original boxes and polygons.
        blocks: Source blocks with raw and normalized text references.
        image_boxes: Native image placements in source units.
        tables: Phase 2 physical table data in the same record.
        warnings: Explicit limitations of the available evidence.
    """

    record_index: int = Field(ge=0)
    page_number: int
    source_document_id: str
    format: str | None = None
    sheet_name: str | None = None
    slide_number: int | None = None
    language: str
    direction: Literal["ltr", "rtl", "unknown"] = "unknown"
    width: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    height: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    rotation: Literal[0, 90, 180, 270] | None = None
    coordinate_space: str | None = None
    ocr_provider: str | None = None
    needs_ocr_review: bool = False
    blocks: list[LayoutBlock]
    image_boxes: list[BoundingBox] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    regions: list[LayoutRegion] = Field(default_factory=list)
    relationships: list[LayoutRelationship] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def bind_evidence(self) -> Self:
        """Resolve page-local references and derive boxes from the source frame.

        Returns:
            A page with consistent normalized geometry.

        Raises:
            ValueError: If dimensions are incomplete, IDs conflict or links dangle.
        """
        if (self.width is None) != (self.height is None):
            raise ValueError("Both page dimensions are required together")
        ids = {block.block_id for block in self.blocks}
        if len(ids) != len(self.blocks):
            raise ValueError("Duplicate block ID within layout record")
        if len({region.id for region in self.regions}) != len(self.regions):
            raise ValueError("Duplicate region ID within layout record")
        for region in self.regions:
            if not ids.issuperset(region.block_ids):
                raise ValueError("Region references an unknown block")
        for link in self.relationships:
            if link.source == link.target or not {link.source, link.target} <= ids:
                raise ValueError("Relationship requires two distinct local blocks")
        for items in (self.blocks, self.regions):
            for index, item in enumerate(items):
                normalized = None
                if item.bbox is not None and self.width and self.height:
                    normalized = item.bbox.normalized(self.width, self.height)
                if normalized != item.normalized_bbox:
                    items[index] = item.model_copy(
                        update={"normalized_bbox": normalized}
                    )
        return self


class LayoutDocument(BaseModel):
    """Keep layout records in loader order with the caller-selected document type."""

    document_id: str
    language: str
    document_type: DocumentKind = DocumentKind.DOCUMENT
    pages: list[LayoutPage]

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        """Verify document identity and source record order.

        Returns:
            The validated document.

        Raises:
            ValueError: If the records are out of order.
        """
        if any(index != page.record_index for index, page in enumerate(self.pages)):
            raise ValueError("Layout record indices must follow loader order")
        return self
