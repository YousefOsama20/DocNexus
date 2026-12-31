import io

import pymupdf
import pytest
from PIL import Image

from helpers.config import get_settings
from models.schemas.Layout import LayoutDocument, LayoutRegion
from models.schemas.ProcessingJob import ProcessingJob
from services.document_processing.parsers.PDFParser import _render_page
from services.layout.BaseLayoutProvider import PageRaster
from services.layout.LayoutInput import prepare_layout


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_cropped_pdf_job_and_layout(api_client, rotation, monkeypatch):
    """Compare native, rendered and saved source geometry at every quarter turn.

    Args:
        api_client: Application client with isolated project storage.
        rotation: Clockwise PDF display rotation.
        monkeypatch: Fixture to disable optional OCR for deterministic parsing.
    """
    monkeypatch.setenv("OCR_ENABLED", "False")
    logo = io.BytesIO()
    Image.new("RGB", (20, 20), "blue").save(logo, "PNG")
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((150, 180), "INVOICE", fontsize=24, fontname="hebo")
        page.insert_image(pymupdf.Rect(350, 200, 400, 250), stream=logo.getvalue())
        page.set_cropbox(pymupdf.Rect(50, 100, 550, 750))
        page.set_rotation(rotation)
        text_box = page.get_text("blocks")[0][:4]
        display_size = (page.rect.width, page.rect.height)
        settings = get_settings()
        settings.PDF_RENDER_DPI = 144
        raster = PageRaster(*_render_page(page, settings))
        assert raster.image.shape[:2] == (display_size[1] * 2, display_size[0] * 2)
        pixels = [
            tuple(pymupdf.Point(x, y) * page.rotation_matrix * pymupdf.Matrix(2, 2))
            for x, y in [(300, 100), (350, 100), (350, 150), (300, 150)]
        ]
        region = LayoutRegion(
            id="logo",
            provider="test",
            type="image",
            polygon=raster.source_polygon(pixels),
        )
        upload = api_client.post(
            "/api/v1/data/upload/demo",
            files={"file": ("invoice.pdf", pdf.tobytes(), "application/pdf")},
        )
    assert upload.status_code == 200, upload.text
    body = {"file_id": upload.json()["file_id"], "document_type": "custom_document"}
    submitted = api_client.post("/api/v1/data/jobs/demo", json=body)
    assert submitted.status_code == 200, submitted.text
    stored = api_client.get("/api/v1/data/jobs/demo/" + submitted.json()["job_id"])
    job = ProcessingJob.model_validate(stored.json())
    assert job.status == "completed"
    source = job.result.document
    original = source.pages[0].metadata
    assert (original["width"], original["height"]) == display_size
    layout = prepare_layout(source)
    assert layout.document_type == job.document_type == "custom_document"
    assert LayoutDocument.model_validate_json(layout.model_dump_json()) == layout
    record = layout.pages[0]
    assert (record.width, record.height, record.rotation) == (500, 650, rotation)
    assert record.coordinate_space == "unrotated_pdf_points"
    assert record.image_boxes[0].root == pytest.approx((300, 100, 350, 150), abs=1e-4)
    assert region.bbox.root == pytest.approx(record.image_boxes[0].root, abs=1e-4)
    title = record.blocks[0]
    assert title.raw_text == source.pages[0].blocks[0].raw_text
    assert source.pages[0].raw_text[title.start : title.end] == "INVOICE"
    assert title.source == "native"
    assert title.metadata["font_size"] == 24 and title.metadata["bold"]
    assert title.bbox.root == pytest.approx(text_box, abs=1e-4)
    assert title.normalized_bbox.root == pytest.approx(
        [edge / side * 1000 for edge, side in zip(text_box, [500, 650, 500, 650])],
        abs=1e-4,
    )
