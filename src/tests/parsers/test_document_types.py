from io import BytesIO

from PIL import Image


def test_manual_document_types(api_client, monkeypatch):
    """Check that one upload can be processed under four independent choices."""
    monkeypatch.setenv("FILE_ALLOWED_TYPES", '["image/png"]')
    monkeypatch.setenv("OCR_ENABLED", "False")
    image = BytesIO()
    Image.new("RGB", (100, 60), "white").save(image, "PNG")
    response = api_client.post(
        "/api/v1/data/upload/demo", files={"file": ("scan.png", image.getvalue(), "image/png")}
    )
    file_id = response.json()["file_id"]
    choices = ("passport", "national_id_card", "custom_document", "document")
    schemas = api_client.get("/openapi.json").json()["components"]["schemas"]
    assert schemas["DocumentKind"]["enum"] == list(choices)

    job_ids = set()
    for kind in choices:
        body = {"file_id": file_id, "document_type": kind}
        submitted = api_client.post("/api/v1/data/jobs/demo", json=body)
        assert submitted.status_code == 200
        job = submitted.json()
        assert job["status"] == "completed"
        assert job["document_type"] == job["result"]["document"]["document_type"] == kind
        assert job["result"]["chunks"][0]["metadata"]["document_type"] == kind
        assert api_client.post("/api/v1/data/jobs/demo", json=body).json() == job
        job_ids.add(job["job_id"])
    assert len(job_ids) == 4
    assert api_client.post("/api/v1/data/jobs/demo", json={"file_id": file_id}).json() == job

    body = {"file_id": file_id, "document_type": "passport"}
    chunks = api_client.post("/api/v1/data/process/demo", json=body).json()
    assert chunks[0]["metadata"]["document_type"] == "passport"
    document = api_client.post("/api/v1/nlp/preprocess/demo", json=body).json()
    assert document["document_type"] == "passport"
    for endpoint in ("data/process", "data/jobs", "nlp/preprocess"):
        invalid = api_client.post(f"/api/v1/{endpoint}/demo", json={**body, "document_type": "invoice"})
        assert invalid.status_code == 422
