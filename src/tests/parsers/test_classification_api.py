from controllers.ClassificationController import ClassificationController

BASE = "/api/v1/classification"


def test_classify_upload_and_job(api_client):
    """Compare upload and job classification and verify attachment and OCR review.

    Args:
        api_client: Test API client with temporary project storage.
    """
    raw = "فَاتُورَة ضَرِيبِيَّة\nرقم الفاتورة: ١٧\nضريبة القيمة المضافة: ١٥"
    upload = api_client.post(
        "/api/v1/data/upload/demo",
        files={"file": ("bill.txt", raw.encode(), "text/plain")},
    )
    assert upload.status_code == 200
    body = {"file_id": upload.json()["file_id"]}
    result = api_client.post(BASE + "/file/demo", json=body)
    assert result.status_code == 200, result.text
    assert result.json()["extraction_route"] == "invoice_extractor"
    job = api_client.post("/api/v1/data/jobs/demo", json={**body, "chunk_size": 1000})
    assert job.status_code == 200, job.text
    source = job.json()["result"]["document"]
    assert source["pages"][0]["raw_text"] == raw
    import copy

    bundle = copy.deepcopy(source)
    attachment = copy.deepcopy(bundle["pages"][0])
    attachment["metadata"]["attachment_filename"] = "other.txt"
    bundle["pages"].append(attachment)
    review = api_client.post(BASE + "/document", json=bundle).json()
    assert review["reason"] == "multiple_documents" and review["requires_review"]
    classified = api_client.post(BASE + "/document", json=source)
    assert classified.json()["document_type"] == "invoice"
    source["pages"][0]["metadata"]["needs_ocr_review"] = True
    assert (
        api_client.post(BASE + "/document", json=source).json()["extraction_route"]
        == "manual_review"
    )


def test_classify_text_and_errors(api_client, monkeypatch):
    """Check inline classification, request validation and sanitized errors.

    Args:
        api_client: Test API client.
        monkeypatch: Fixture for replacing the classification controller.
    """
    post = api_client.post
    assert (
        post(BASE + "/text", json={"text": "Purchase Order\nSupplier: North"}).json()[
            "document_type"
        ]
        == "purchase_order"
    )
    assert post(BASE + "/text", json={"text": ""}).json()["requires_review"]
    assert (
        post(BASE + "/text", json={"text": "Invoice", "label": "invoice"}).status_code
        == 422
    )
    assert post(BASE + "/file/demo", json={"file_id": "../a.txt"}).status_code == 422
    assert post(BASE + "/file/demo", json={"file_id": "missing.txt"}).status_code == 404
    assert BASE + "/document" in api_client.get("/openapi.json").json()["paths"]

    def fail(*args):
        """Simulate a classification failure with a private message.

        Args:
            *args: Controller arguments ignored by the stub.

        Raises:
            RuntimeError: Always, to test error redaction.
        """
        raise RuntimeError("confidential")

    monkeypatch.setattr(ClassificationController, "classify_text", fail)
    response = post(BASE + "/text", json={"text": "Invoice"})
    assert response.status_code == 500 and "confidential" not in response.text
