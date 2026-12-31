import numpy as np
import pytest
from langchain_core.documents import Document

from helpers.NLPSettings import NLPSettings
from models.schemas.BoundingBox import BoundingBox
from models.schemas.Layout import (
    LayoutDocument,
    LayoutPage,
    LayoutRegion,
    LayoutRelationship,
)
from models.schemas.OCRBlock import OCRBlock
from models.schemas.OCRResult import OCRResult
from services.image_processing.CoordinateMapper import CoordinateMapper
from services.image_processing.ImageGeometry import ImageGeometry
from services.layout.BaseLayoutProvider import (
    BaseLayoutProvider,
    LayoutPrediction,
    PageRaster,
)
from services.layout.LayoutInput import prepare_layout
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline


def preprocess(*records, **options):
    """Create real Phase 2 mappings for a test.

    Args:
        *records: Ordered loader records.
        **options: NLP settings overrides.

    Returns:
        The preprocessed document.
    """
    return NLPPreprocessingPipeline(NLPSettings(**options)).process(records, "example")


def test_boxes_and_page_edges():
    """Check source preservation, asymmetric overlap, IoU and clipping."""
    region = BoundingBox((0, 0, 2000, 1000))
    word = BoundingBox((100, 50, 250, 80))
    assert (word.width, word.height, word.center) == (150, 30, (175, 65))
    assert word.coverage(region) == 1
    assert region.coverage(word) == word.iou(region) == 4500 / 2_000_000
    assert word.normalized(2000, 1000).root == (50, 50, 125, 80)
    assert word.root == (100, 50, 250, 80)
    assert word.iou(BoundingBox((175, 50, 325, 80))) == pytest.approx(1 / 3)
    assert word.intersection_area(BoundingBox((250, 50, 300, 80))) == 0
    assert word.normalized(100, 100) is None
    partial = BoundingBox((-0.5, 0, 1, 12))
    assert partial.normalized(100_000, 10).root == (0, 0, 0.01, 1000)
    assert partial.root == (-0.5, 0, 1, 12)


def test_reject_invalid_geometry():
    """Reject nonfinite, reversed or degenerate coordinates and page sizes."""
    for edges in [(1, 2, 1, 3), (0, 2, 1, 1), (0, 1, 2, float("inf")), (0, 0, 1)]:
        with pytest.raises(ValueError):
            BoundingBox.model_validate(edges)
    for width in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            BoundingBox((0, 0, 1, 1)).normalized(width, 20)
    with pytest.raises(ValueError):
        BoundingBox.from_polygon([(0, 0), (1, float("nan")), (2, 3)])


def test_raster_restores_source_vertices_before_bounding():
    """Undo perspective and rotation before converting raster pixels to page units."""
    image = np.zeros((120, 180), dtype=np.uint8)
    corners = np.array([[6, 12], [150, 5], [166, 90], [16, 113]])
    corrected, perspective = ImageGeometry.perspective_correction(image, corners)
    rotated, rotation = ImageGeometry.rotate(corrected, -90)
    mapper = CoordinateMapper()
    mapper.add_transform(perspective)
    mapper.add_transform(rotation)
    raster = PageRaster(rotated, lambda p: (p[0] / 2, p[1] / 2), mapper)
    height, width = rotated.shape
    polygon = raster.source_polygon(
        [
            (width - 1, 0),
            (width - 1, height - 1),
            (0, height - 1),
            (0, 0),
        ]
    )
    np.testing.assert_allclose(polygon, corners / 2, atol=1e-4)
    region = LayoutRegion(id="form", type="form", polygon=polygon, provider="test")
    assert region.bbox.root == pytest.approx((3, 2.5, 83, 56.5), abs=1e-4)


def test_ocr_evidence_after_expansion_deletion_and_digit_conversion():
    """Trace mixed text through replacements and preserve the original OCR polygon."""
    words = ["ﻻ", "ـ", "INV-٠٠٧"]
    ocr = OCRResult(
        provider="test",
        needs_review=True,
        blocks=[
            OCRBlock(text, [[x, 20], [x + 35, 20], [x + 35, 40], [x, 40]], 0.88, "word")
            for text, x in zip(words, [150, 100, 10])
        ],
    )
    metadata = dict(
        ocr.metadata(),
        width=200,
        height=100,
        coordinate_space="exif_oriented_image_pixels",
    )
    del metadata["ocr_blocks"][0]["bounding_box"]
    source = preprocess(
        Document(page_content=" ".join(words), metadata=metadata),
        NLP_ARABIC_REMOVE_TATWEEL=True,
    )
    page = source.pages[0]
    before = source.model_dump_json()
    layout = prepare_layout(source)
    record = layout.pages[0]
    assert record.ocr_provider == "test" and record.needs_ocr_review
    expanded, deleted, number = record.blocks
    assert expanded.source == "ocr" and expanded.metadata["confidence"] == 0.88
    assert expanded.normalized_bbox.root == (750, 200, 925, 400)
    assert expanded.metadata["polygon"] == ocr.blocks[0].polygon
    assert expanded.normalization_ambiguous and deleted.normalization_ambiguous
    assert deleted.normalized_start == deleted.normalized_end
    for block, expected in [(expanded, "لا"), (number, "INV-007")]:
        start, end = block.normalized_start, block.normalized_end
        assert page.normalized_text[start:end] == expected
        mappings = page.trace(start, end)
        assert (mappings[0].raw_start, mappings[-1].raw_end) == (block.start, block.end)
    assert LayoutDocument.model_validate_json(layout.model_dump_json()) == layout
    expanded.metadata["polygon"][0][0] = 0
    assert source.model_dump_json() == before


def test_ambiguous_match_and_legacy_pdf():
    """Preserve uncertain alignments and omit normalization on unknown PDF axes."""
    record = Document(
        page_content="Total\nTotal",
        metadata={
            "format": "pdf",
            "width": 300,
            "height": 200,
            "text_blocks": [{"text": "Total", "bounding_box": [10, 20, 40, 30]}],
        },
    )
    source = preprocess(record)
    page = prepare_layout(source).pages[0]
    assert "pdf_rotation_unknown" in page.warnings
    block = next(b for b in page.blocks if b.bbox)
    assert block.ambiguous and (block.start, block.end) == (0, 11)
    assert block.bbox.root == (10, 20, 40, 30) and block.normalized_bbox is None
    source.pages[0].metadata["rotation"] = 270
    recovered = prepare_layout(source).pages[0]
    assert (recovered.width, recovered.height) == (200, 300)


def test_structural_records_and_incomplete_inputs():
    """Keep cells and duplicate page numbers distinct while flagging missing data."""
    record = Document(
        page_content="A1: 12",
        metadata={
            "format": "xlsx",
            "sheet_name": "Items",
            "page_number": 1,
            "rows": [[{"coordinate": "A1", "value": 12}]],
            "extracted_tables": [
                {
                    "table_index": 0,
                    "row_count": 1,
                    "column_count": 1,
                    "cells": [{"row": 0, "column": 0, "value": 12}],
                }
            ],
        },
    )
    other = Document(page_content="ABC", metadata={"document_id": "mail#attachment-2"})
    source = preprocess(record, other, Document(page_content=""))
    source.pages[1].mappings.clear()
    source.pages[1].blocks[0].metadata["bounding_box"] = [1, 1, 1, 2]
    first, second, empty = prepare_layout(source).pages
    assert first.record_index == 0 and second.record_index == 1
    assert first.page_number == second.page_number == 1
    assert first.sheet_name == "Items" and first.tables[0].cells[0].value == 12
    assert first.blocks[0].metadata["coordinate"] == "A1"
    assert first.blocks[0].bbox is None and "missing_block_geometry" in first.warnings
    assert second.source_document_id == "mail#attachment-2"
    assert second.blocks[0].normalized_start is None
    assert {"missing_text_mappings", "invalid_block_geometry"} <= set(second.warnings)
    assert empty.blocks == [] and empty.regions == []


def test_inconsistent_sources_and_predictions():
    """Reject invalid offsets, dangling relationships and local ID collisions."""
    source = preprocess(
        Document(page_content="Total\n123"), Document(page_content="Other")
    )
    first, second = prepare_layout(source).pages
    key, value = [b.block_id for b in first.blocks]
    foreign = second.blocks[0].block_id
    region = LayoutRegion(
        id="r", type="key_value", provider="test", block_ids=[key, value]
    )
    for changes in [
        {"blocks": [first.blocks[0]] * 2},
        {"regions": [region, region]},
        {
            "regions": [
                LayoutRegion(
                    id="r", type="unknown", provider="test", block_ids=[foreign]
                )
            ]
        },
        {
            "relationships": [
                LayoutRelationship(source=key, target=foreign, provider="test")
            ]
        },
        {
            "relationships": [
                LayoutRelationship(source=key, target=key, provider="test")
            ]
        },
    ]:
        with pytest.raises(ValueError):
            LayoutPage.model_validate({**dict(first), **changes})
    source.pages[0].blocks[0].end = 100
    with pytest.raises(ValueError, match="outside raw text"):
        prepare_layout(source)
    source.pages[0].mappings[0].start = 1
    with pytest.raises(ValueError, match="mapping"):
        prepare_layout(source)


def test_provider_binds_blocks_and_normalizes_regions():
    """Exercise the detector contract independently of any recognition engine."""

    class ExampleProvider(BaseLayoutProvider):
        """Return a fixed pair to check the provider boundary."""

        def detect(self, page, raster=None):
            """Connect the supplied page's two blocks.

            Args:
                page: The prepared record.
                raster: Unused optional pixels.

            Returns:
                A prediction with one region and one relationship.
            """
            key, value = [block.block_id for block in page.blocks]
            return LayoutPrediction(
                regions=[
                    LayoutRegion(
                        id="r",
                        provider="test",
                        type="key_value",
                        block_ids=[key, value],
                        bbox=[10, 20, 100, 60],
                        reading_order=0,
                    )
                ],
                relationships=[
                    LayoutRelationship(source=key, target=value, provider="test")
                ],
            )

    record = Document(page_content="Total\n123", metadata={"width": 200, "height": 100})
    prepared = prepare_layout(preprocess(record)).pages[0]
    result = ExampleProvider().analyze(prepared)
    assert not prepared.regions and not prepared.relationships
    assert result.regions[0].normalized_bbox.root == (50, 200, 500, 600)
    assert result.relationships[0].target == prepared.blocks[1].block_id
