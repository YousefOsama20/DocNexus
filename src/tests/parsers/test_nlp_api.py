import pytest
from fastapi.testclient import TestClient

from controllers import NLPController


def test_nlp_upload(api_client: TestClient) -> None:
    """Compare uploaded evidence with normalized processing chunks.

    Args:
        api_client: Test API client with temporary storage.
    """
    raw = "Payment  Status: Not Paid\n\nINV-\u0661\u0662"
    upload = api_client.post("/api/v1/data/upload/demo",
                             files={"file": ("bill.txt", raw.encode(), "text/plain")})
    assert upload.status_code == 200
    body = {"file_id": upload.json()["file_id"]}
    response = api_client.post("/api/v1/nlp/preprocess/demo", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["document_id"] == body["file_id"]
    page = response.json()["pages"][0]
    assert page["raw_text"] == raw
    assert page["normalized_text"] == "Payment Status: Not Paid\n\nINV-12"
    assert page["patterns"][0]["block_ids"] == [page["blocks"][-1]["block_id"]]
    assert page["mappings"] and page["sentences"] and page["paragraphs"]
    chunks = api_client.post("/api/v1/data/process/demo", json=body)
    assert chunks.json()[0]["page_content"] == page["normalized_text"]


def test_inline_and_config(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check inline normalization and public configuration filtering.

    Args:
        api_client: Test API client.
        monkeypatch: Fixture for overriding digit normalization and custom patterns.
    """
    monkeypatch.setenv("NLP_DIGIT_NORMALIZATION_ENABLED", "false")
    monkeypatch.setenv("NLP_CUSTOM_PATTERNS", '{"branch":"BR-[0-9]+"}')
    config = api_client.get("/api/v1/nlp/config").json()
    assert config["NLP_DIGIT_NORMALIZATION_ENABLED"] is False
    assert all(k.startswith("NLP_") for k in config)
    assert "NLP_CUSTOM_PATTERNS" not in config
    url = "/api/v1/nlp/preprocess-text"
    result = api_client.post(url, json={"text": "INV-\u0661", "document_id": "test"}).json()
    assert result["document_id"] == "test"
    assert result["pages"][0]["normalized_text"] == "INV-\u0661"
    assert api_client.post(url, json={"text": ""}).json()["document_id"] == "inline"
    assert api_client.post(url, json={"text": None}).status_code == 422
    assert api_client.get("/openapi.json").status_code == 200


def test_nlp_errors(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check path rejection, missing uploads and processing error redaction.

    Args:
        api_client: Test API client.
        monkeypatch: Fixture for replacing inline preprocessing.
    """
    url = "/api/v1/nlp/preprocess/"
    for project, name in [("demo", "../a.txt"), ("demo", "a\\b.txt"), ("..%5Cother", "a.txt")]:
        assert api_client.post(url + project, json={"file_id": name}).status_code == 422
    assert api_client.post(url + "demo", json={"file_id": "missing.txt"}).status_code == 404

    def fail(*args: object) -> None:
        """Simulate a preprocessing failure with a private message.

        Args:
            *args: Controller arguments ignored by the stub.

        Raises:
            RuntimeError: Always, to test error redaction.
        """
        raise RuntimeError("private")

    monkeypatch.setattr(NLPController, "preprocess_text", fail)
    response = api_client.post("/api/v1/nlp/preprocess-text", json={"text": "test"})
    assert response.status_code == 500
    assert "private" not in response.text
