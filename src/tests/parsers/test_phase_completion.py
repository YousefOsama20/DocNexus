import hashlib

import pymupdf
import pytest
from docx import Document

from models.schemas.PreprocessedDocument import Block
from services.document_processing.ParserFactory import get_parser
from services.nlp_preprocessing.EvidenceMapper import EvidenceMapper


def upload(client, name, contents, mime="text/plain"):
    """Submit an upload to the demo project in the test API.

    Args:
        client: Test API client.
        name: Uploaded filename.
        contents: File payload.
        mime: Declared content type.

    Returns:
        The test client response.
    """
    return client.post("/api/v1/data/upload/demo", files={"file": (name, contents, mime)})


def test_validation_and_duplicate_metadata(api_client):
    """Verify upload rejection signals, digest deduplication, and stored metadata.

    Args:
        api_client: Configured test API client.
    """
    assert upload(api_client, "empty.txt", b"").json()["signal"] == "file_empty"
    assert upload(api_client, "bad.pdf", b"%PDF-1.7 broken", "application/pdf").json()["signal"] == "file_corrupted"
    assert upload(api_client, "bad.txt", b"hello", "application/pdf").json()["signal"] == "file_type_mismatch"
    content = b"Invoice 123"
    first = upload(api_client, "first.txt", content).json()
    second = upload(api_client, "second.txt", content).json()
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert first["file_id"] == second["file_id"]
    assert first["sha256"] == hashlib.sha256(content).hexdigest()
    metadata = api_client.get(f"/api/v1/data/documents/demo/{first['file_id']}").json()
    assert metadata["filename"] == "first.txt"
    assert metadata["size"] == len(content)


def test_password_protected_pdf(api_client, tmp_path):
    """Verify that encrypted PDFs are rejected with the password-protected signal.

    Args:
        api_client: Configured test API client.
        tmp_path: Temporary directory for the encrypted PDF.
    """
    path = tmp_path / "locked.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256,
                 owner_pw="owner-password", user_pw="user-password")
    response = upload(api_client, path.name, path.read_bytes(), "application/pdf")
    assert response.status_code == 400
    assert response.json()["signal"] == "file_password_protected"


def test_evidence_intervals_and_mutation():
    """Verify evidence lookup after block mutation and rejection of invalid
        intervals.
    """
    mapper = EvidenceMapper("abc def")
    a = Block(block_id="a", block_type="line", raw_text="abc", start=0, end=3, metadata={})
    b = Block(block_id="b", block_type="line", raw_text="def", start=4, end=7, metadata={})
    blocks = [b, a]
    assert mapper.references(blocks, 0, 3) == ["a"]
    blocks[:] = [b]
    assert mapper.references(blocks, 0, 3) == []
    for start, end in [(-1, 2), (2, 2), (0, 8)]:
        with pytest.raises(ValueError):
            mapper.references(blocks, start, end)


def test_word_merge_and_digital_pdf_tables(tmp_path):
    """Verify merged Word cells and native table coordinates in a rotated PDF.

    Args:
        tmp_path: Temporary directory for both documents.
    """
    file = tmp_path / "merged.docx"
    doc = Document()
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(1, 1)).text = "Merged"
    doc.save(file)
    result = get_parser(str(file)).load()[0].metadata["extracted_tables"][0]
    assert len(result["cells"]) == 1
    assert result["cells"][0]["row_span"] == result["cells"][0]["column_span"] == 2
    path = tmp_path / "table.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for x in (50, 150, 250):
            page.draw_line((x, 50), (x, 110))
        for y in (50, 80, 110):
            page.draw_line((50, y), (250, y))
        for x, y, text in [(60, 70, "Item"), (160, 70, "Price"), (60, 100, "Pen"), (160, 100, "4")]:
            page.insert_text((x, y), text)
        page.set_rotation(90)
        pdf.save(path)
    result = get_parser(str(path)).load()[0].metadata["extracted_tables"][0]
    assert result["row_count"] == result["column_count"] == 2
    assert [cell["value"] for cell in result["cells"]] == ["Item", "Price", "Pen", "4"]
    assert all(cell["bounding_box"] for cell in result["cells"])


def test_job_idempotency_and_checkpoint_retry(api_client, monkeypatch):
    """Verify job identity and checkpoint recovery after a chunking failure.

    Args:
        api_client: Test API client with temporary project storage.
        monkeypatch: Fixture for replacing and restoring the chunking method.
    """
    from controllers.ProcessController import ProcessController

    file_id = upload(api_client, "invoice.txt", b"Invoice 123").json()["file_id"]
    options = {"file_id": file_id, "document_type": "national_id_card"}
    original = ProcessController.process_file_content

    def fail(*args, **kwargs):
        """Simulate a chunking failure during job execution.

        Args:
            *args: Positional arguments ignored by the stub.
            **kwargs: Keyword arguments ignored by the stub.

        Raises:
            RuntimeError: Always, to exercise job recovery.
        """
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(ProcessController, "process_file_content", fail)
    job = api_client.post("/api/v1/data/jobs/demo", json=options).json()
    assert job["status"] == "failed"
    assert job["checkpoint"] == "preprocessed"
    assert job["attempts"] == 1
    monkeypatch.setattr(ProcessController, "process_file_content", original)
    url = f"/api/v1/data/jobs/demo/{job['job_id']}"
    result = api_client.post(url + "/retry").json()
    assert result["status"] == "completed"
    assert result["attempts"] == 2
    assert result["document_type"] == result["result"]["document"]["document_type"] == "national_id_card"
    assert result["result"]["chunks"][0]["metadata"]["document_type"] == "national_id_card"
    assert result["result"]["document"]["pages"][0]["raw_text"] == "Invoice 123"
    assert api_client.get(url).json() == result
    assert api_client.post("/api/v1/data/jobs/demo", json=options).json() == result


def test_ocr_reading_order_survives_coordinate_mapping(api_client, monkeypatch):
    """Verify recognition reading order survives coordinate transformation.

    Args:
        api_client: Configured API fixture supplying settings.
        monkeypatch: Fixture for replacing OCR inference.
    """
    import numpy as np

    from helpers.config import get_settings
    from models.schemas.OCRBlock import OCRBlock
    from services.ocr.OCRService import OCRService, reading_text
    from services.ocr.providers.TesseractProvider import TesseractProvider

    def recognize(self, image, language):
        """Return deterministic recognition blocks for the test.

        Args:
            image: Input image supplied by the OCR service.
            language: Requested recognition language.

        Returns:
            Two synthetic line-level OCR blocks.
        """
        return [
            OCRBlock("First", [[10, 10], [50, 10], [50, 20], [10, 20]], .99, "line"),
            OCRBlock("Second", [[10, 30], [50, 30], [50, 40], [10, 40]], .99, "line"),
        ]

    monkeypatch.setattr(TesseractProvider, "recognize", recognize)
    settings = get_settings().model_copy(update={"OCR_ENABLED": True, "OCR_PROVIDER": "tesseract",
                                                 "IMAGE_PREPROCESSING_ENABLED": False})
    result = OCRService(settings).process_image(
        np.zeros((60, 60, 3), dtype=np.uint8), map_point=lambda p: [60-p[0], 60-p[1]],
    )
    assert result.raw_text == reading_text(result.blocks) == "First\nSecond"


def test_table_metric_counts_incorrect_spans():
    """Verify exact cell metrics reject incorrect merge spans."""
    from services.document_processing.evaluate_tables import score_tables

    expected = [(0, {"table_index": 0, "row_count": 1, "column_count": 2,
                    "cells": [{"row": 0, "column": 0, "column_span": 2, "value": "Total"}]})]
    actual = [(0, {"table_index": 0, "row_count": 1, "column_count": 2,
                  "cells": [{"row": 0, "column": 0, "value": "Total"}]})]
    assert score_tables(expected, expected)["f1"] == 1
    assert score_tables(expected, actual)["f1"] == 0


def test_celery_task_uses_persistent_job(api_client, monkeypatch):
    """Verify repeated Celery task execution reuses the completed job.

    Args:
        api_client: Test API client with temporary project storage.
        monkeypatch: Pytest patching fixture unused by this test.
    """
    pytest.importorskip("celery")
    from routes.schemes.data import ProcessRequest
    from services.document_processing.Jobs import JobStore
    from services.document_processing.Worker import process_job

    file_id = upload(api_client, "worker.txt", b"Invoice 456").json()["file_id"]
    store = JobStore("demo")
    job_id = store.create(ProcessRequest(file_id=file_id))
    process_job.apply(args=("demo", job_id), throw=True)
    assert store.get(job_id).status == "completed"
    process_job.apply(args=("demo", job_id), throw=True)
    assert store.get(job_id).attempts == 1


@pytest.mark.parametrize("orientation,positions", [
    (0, [140, 80, 20]),
    (1, [20, 80, 140]),
])
def test_paddle_vertical_reading_order(orientation, positions):
    """Verify vertical OCR reading order for both textline orientations.

    Args:
        orientation: Predicted textline orientation.
        positions: Horizontal line positions in expected reading order.
    """
    from models.schemas.OCRBlock import OCRBlock
    from services.ocr.OCRService import reading_text

    blocks = [
        OCRBlock(text, [[x, 10], [x+20, 10], [x+20, 100], [x, 100]], .99, "line",
                 {"textline_orientation": orientation})
        for text, x in reversed(list(zip(["First", "Second", "Third"], positions)))
    ]
    assert reading_text(blocks) == "First\nSecond\nThird"


@pytest.mark.parametrize("fixture_name,mime", [
    ("pdf_file", "application/pdf"),
    ("docx_file", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ("xlsx_file", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ("xls_file", "application/vnd.ms-excel"),
    ("pptx_file", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    ("eml_file", "message/rfc822"),
    ("msg_file", "application/vnd.ms-outlook"),
])
def test_structured_evidence_for_binary_parsers(api_client, request, fixture_name, mime):
    """Verify source metadata and evidence offsets for binary document formats.

    Args:
        api_client: Configured test API client.
        request: Pytest fixture lookup request.
        fixture_name: Name of the document fixture.
        mime: Declared content type.
    """
    path = request.getfixturevalue(fixture_name)
    file_id = upload(api_client, path.name, path.read_bytes(), mime).json()["file_id"]
    response = api_client.post("/api/v1/nlp/preprocess/demo", json={"file_id": file_id})
    assert response.status_code == 200, response.text
    for page in response.json()["pages"]:
        assert page["metadata"]["source"]
        raw = page["raw_text"]
        for block in page["blocks"]:
            assert 0 <= block["start"] <= block["end"] <= len(raw)
            if not block["ambiguous"]:
                assert raw[block["start"]:block["end"]].strip() == block["raw_text"].strip()
        if raw.strip():
            assert page["blocks"]


@pytest.mark.parametrize("name,content,mime", [
    ("inv.csv", b"ID,Price\n123,25", "text/csv"),
    ("inv.txt", b"Invoice 123", "text/plain"),
    ("inv.md", b"# Invoice 123", "text/markdown"),
    ("inv.json", b'{"id":123}', "application/json"),
    ("inv.xml", b"<id>123</id>", "application/xml"),
    ("inv.html", b"<p>Invoice 123</p>", "text/html"),
])
def test_structured_evidence_for_text_parsers(api_client, name, content, mime):
    """Verify source metadata and exact evidence offsets for textual formats.

    Args:
        api_client: Configured test API client.
        name: Uploaded filename.
        content: File payload.
        mime: Declared content type.
    """
    file_id = upload(api_client, name, content, mime).json()["file_id"]
    response = api_client.post("/api/v1/nlp/preprocess/demo", json={"file_id": file_id})
    assert response.status_code == 200, response.text
    page = response.json()["pages"][0]
    assert page["metadata"]["source"]
    for block in page["blocks"]:
        assert page["raw_text"][block["start"]:block["end"]] == block["raw_text"]
    assert page["blocks"]
