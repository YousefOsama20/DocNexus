from email.message import EmailMessage

import pytest


def upload_and_process(client, filename, payload, mime_type):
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
    records = upload_and_process(api_client, f"invoice.{extension}", content, mime_type)
    assert records[0]["metadata"]["format"] == expected_format


def test_eml_links_nested_and_valid_attachments(api_client, eml_file):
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
