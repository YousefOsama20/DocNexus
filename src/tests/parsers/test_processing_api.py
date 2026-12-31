from email.message import EmailMessage

import pytest


def upload_and_process(client, filename, payload, mime_type):
    """Upload a fixture and submit its returned identifier for processing.

    Args:
        client: FastAPI test client.
        filename: Filename reported to the upload endpoint.
        payload: Bytes sent as the uploaded file.
        mime_type: MIME type reported for the upload.

    Returns:
        Decoded JSON from the processing response.

    Raises:
        AssertionError: If upload or processing fails to return HTTP 200.
    """
    response = client.post("/api/v1/data/upload/demo", files={"file": (filename, payload, mime_type)})
    assert response.status_code == 200, response.text
    response = client.post(
        "/api/v1/data/process/demo",
        json={"file_id": response.json()["file_id"], "chunk_size": 1000},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize(
    "fixture_name,mime_type,expected_format",
    [
        ("pdf_file", "application/pdf", "pdf"),
        ("docx_file", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
        ("xls_file", "application/vnd.ms-excel", "xls"),
        ("xlsx_file", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
        ("pptx_file", "application/vnd.openxmlformats-officedocument.presentationml.presentation", "pptx"),
    ],
)
def test_process_uploaded_binary_document(api_client, request, fixture_name, mime_type, expected_format):
    """Verify processing of uploaded binary documents preserves their format metadata.

    Args:
        api_client: Configured FastAPI test client.
        request: Pytest request used to look up the input fixture.
        fixture_name: Name of the fixture containing the binary input.
        mime_type: Reported upload MIME type.
        expected_format: Expected parser format identifier.
    """
    file = request.getfixturevalue(fixture_name)
    records = upload_and_process(api_client, file.name, file.read_bytes(), mime_type)
    assert records[0]["metadata"]["format"] == expected_format
    if expected_format == "xlsx":
        assert records[1]["metadata"]["sheet_state"] == "veryHidden"


@pytest.mark.parametrize(
    "extension,mime_type,content,expected_format",
    [
        ("csv", "text/csv", b"ID\n000125", "csv"),
        ("json", "application/json", b'{"invoice": 125}', "json"),
        ("xml", "application/xml", b"<invoice>125</invoice>", "xml"),
        ("html", "text/html", b"<h1>Invoice</h1>", "html"),
        ("htm", "text/html", b"<h1>Invoice</h1>", "html"),
        ("txt", "text/plain", b"Invoice", "txt"),
        ("md", "text/markdown", b"# Invoice", "md"),
    ],
)
def test_process_uploaded_text_document(api_client, extension, mime_type, content, expected_format):
    """Verify that supported text formats can be uploaded and parsed.

    Args:
        api_client: Configured FastAPI test client.
        extension: Suffix used for the upload.
        mime_type: Reported upload MIME type.
        content: Uploaded text bytes.
        expected_format: Expected parser format identifier.
    """
    records = upload_and_process(api_client, f"invoice.{extension}", content, mime_type)
    assert records[0]["metadata"]["format"] == expected_format


def test_eml_links_nested_and_valid_attachments(api_client, eml_file):
    """Verify that processed EML attachments retain parent links and statuses.

    Args:
        api_client: Configured FastAPI test client.
        eml_file: Fixture containing supported, unsupported, invalid, and nested
            attachments.
    """
    records = upload_and_process(api_client, eml_file.name, eml_file.read_bytes(), "message/rfc822")
    assert [record["metadata"]["format"] for record in records] == ["eml", "pdf", "xlsx", "xlsx", "eml", "csv"]
    parent, pdf, sheet, hidden, forwarded, csv = [record["metadata"] for record in records]
    assert parent["document_id"] == pdf["parent_document_id"] == sheet["parent_document_id"]
    assert sheet["document_id"] == hidden["document_id"]
    assert forwarded["parent_document_id"] == parent["document_id"]
    assert csv["parent_document_id"] == forwarded["document_id"]
    assert records[4]["page_content"] == "HTML body"
    assert csv["rows"] == [["ID"], ["000123"]]
    assert [item["status"] for item in parent["attachments"]] == [
        "processing_success", "processing_success", "file_type_not_supported",
        "processing_failed", "processing_success",
    ]


def test_msg_links_csv_and_embedded_message(api_client, msg_file):
    """Verify that MSG attachments link back to their parent message.

    Args:
        api_client: Configured FastAPI test client.
        msg_file: Outlook fixture with a CSV and an embedded message.
    """
    records = upload_and_process(
        api_client, msg_file.name, msg_file.read_bytes(), "application/vnd.ms-outlook"
    )
    parent, attachment, embedded = [record["metadata"] for record in records]
    assert parent["format"] == "msg"
    assert attachment["parent_document_id"] == parent["document_id"]
    assert attachment["rows"] == [["ID"], ["000124"]]
    assert embedded["parent_document_id"] == parent["document_id"]
    assert embedded["subject"] == "Forwarded Outlook invoice"


def test_oversized_attachment_is_rejected_and_empty_email_is_retained(api_client, monkeypatch):
    """Verify that rejecting an oversized attachment preserves the parent email record.

    Args:
        api_client: Configured FastAPI test client.
        monkeypatch: Fixture used to lower the file-size limit before processing.
    """
    email = EmailMessage()
    email.set_content("")
    email.add_attachment(b"x" * (1024 * 1024 + 1), "text", "plain", filename="large.txt")
    response = api_client.post(
        "/api/v1/data/upload/demo",
        files={"file": ("invoice.eml", email.as_bytes(), "message/rfc822")},
    )
    assert response.status_code == 200, response.text
    monkeypatch.setenv("FILE_MAX_SIZE", "1")
    response = api_client.post(
        "/api/v1/data/process/demo", json={"file_id": response.json()["file_id"]}
    )
    assert response.status_code == 200, response.text
    parent, = response.json()
    assert parent["metadata"]["attachments"][0]["status"] == "file_size_exceeded"

@pytest.mark.parametrize(
    "filename,fmt,mime",
    [
        ("invoice.PNG", "PNG", "image/png"),
        ("invoice.jpg", "JPEG", "image/jpeg"),
        ("invoice.jpeg", "JPEG", "image/jpeg"),
    ],
)
def test_process_uploaded_image_returns_ocr_evidence(api_client, monkeypatch, filename, fmt, mime):
    """Verify that an image upload returns OCR text and its bounding box.

    Args:
        api_client: Configured FastAPI test client.
        monkeypatch: Fixture used to enable image uploads and replace provider
            inference.
        filename: Uploaded image name.
        fmt: Pillow image encoder.
        mime: Declared image type.
    """
    from io import BytesIO

    from PIL import Image

    from models.schemas.OCRBlock import OCRBlock
    from services.ocr.providers.TesseractProvider import TesseractProvider

    monkeypatch.setenv("FILE_ALLOWED_TYPES", f'["{mime}"]')
    monkeypatch.setenv("OCR_ENABLED", "True")
    monkeypatch.setenv("OCR_PROVIDER", "tesseract")
    monkeypatch.setenv("IMAGE_PREPROCESSING_ENABLED", "False")

    def recognize(self, image, language):
        """Simulate Tesseract recognition for the upload integration test.

        Args:
            image: Input image supplied to the provider. Unused by this test double.
            language: Requested recognition language. Unused by this test double.

        Returns:
            A list containing a fixed OCR block with known pixel coordinates.
        """
        return [OCRBlock(
            "Invoice 123", [[10, 20], [60, 20], [60, 40], [10, 40]], 0.98, "line"
        )]

    monkeypatch.setattr(TesseractProvider, "recognize", recognize)
    payload = BytesIO()
    Image.new("RGB", (120, 80), "white").save(payload, format=fmt)
    record, = upload_and_process(api_client, filename, payload.getvalue(), mime)
    assert record["page_content"] == "Invoice 123"
    assert record["metadata"]["ocr_provider"] == "tesseract"
    assert record["metadata"]["ocr_blocks"][0]["bounding_box"] == [10, 20, 60, 40]
