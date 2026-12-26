import pytest

pytest.importorskip("sklearn")

import json

from services.classification.ClassifierFactory import registry
from services.classification.evaluate import evaluate
from services.classification.providers.MLClassifier import MLClassifier
from services.classification.training.Dataset import groups, load_split, prepare
from services.classification.training.Demo import samples
from services.classification.training.TrainML import train_models


def test_transitive_and_duplicate_groups():
    """Check transitive grouping and rejection of conflicting duplicate labels."""
    row = samples()[0]
    a = row.model_copy(update={"supplier": "A", "text": "Invoice ١٢"})
    b = row.model_copy(update={"supplier": "B", "template": "b", "text": "Invoice 44"})
    c = row.model_copy(
        update={"supplier": "B", "template": "c", "text": "Tax document"}
    )
    assert len(set(groups([a, b, c]))) == 1
    with pytest.raises(ValueError, match="Conflicting"):
        groups([a, a.model_copy(update={"label": "report"})])


def test_label_queue(tmp_path):
    """Verify exported job text becomes a valid sample after manual labeling.

    Args:
        tmp_path: Temporary directory for job data and labels.
    """
    from pydantic import ValidationError

    from services.classification.training.Dataset import collect, read

    page = {
        "page_number": 1,
        "raw_text": "فاتورة",
        "normalized_text": "فاتورة",
        "metadata": {},
        "blocks": [],
        "language": {},
        "operations": [],
        "mappings": [],
        "bidi_controls": [],
    }
    document = {"document_id": "file", "language": {"code": "ar"}, "pages": [page]}
    (tmp_path / "job.json").write_text(json.dumps({"result": {"document": document}}))
    out = tmp_path / "labels.jsonl"
    assert collect(tmp_path, out) == 1
    with pytest.raises(ValidationError):
        read(out)
    row = json.loads(out.read_text(encoding="utf8"))
    row.update(label="invoice", template="tax-v1")
    out.write_text(json.dumps(row))
    assert read(out)[0].text == "فاتورة"


def test_workflow(tmp_path):
    """Exercise grouped splitting, model selection, evaluation and tamper detection.

    Args:
        tmp_path: Temporary directory for splits and model artifacts.
    """
    data = tmp_path / "splits"
    rows = samples()
    manifest = prepare(
        rows + [rows[0].model_copy(update={"document_id": "copy"})], data
    )
    assert manifest["duplicates_removed"] == 1
    train, val, test = [load_split(data, k) for k in ("train", "validation", "test")]
    assert not {r.template for r in test}.intersection(r.template for r in train + val)
    out = tmp_path / "ml"
    winner = train_models(train, val, out)
    assert len(json.loads((out / "validation.json").read_text())["validation"]) == 9
    model = MLClassifier.load(out / "selected.joblib")
    assert model.version == winner
    assert model.predict("unseenqzxpl").label == "unknown"
    result = evaluate(registry(out / "selected.joblib"), test)
    assert len(result["confusion_matrix"]) == 12 and set(result["by_language"]) == {
        "ar",
        "en",
        "mixed",
    }
    assert result["synthetic"] and result["count"] == len(test)
    (data / "test.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="Modified"):
        load_split(data, "test")


def test_confidence_margin():
    """Verify a narrow lead triggers rejection even above the probability cutoff."""
    import numpy as np

    from services.classification.Confidence import CalibratedClassifier

    class Model(CalibratedClassifier):
        """Simulate two nearly tied leading class scores."""
        def logits(self, texts):
            """Return a fixed score matrix for the margin test.

            Args:
                texts: Input texts ignored by the stub.

            Returns:
                One row of logits with a 0.01 gap between the leaders.
            """
            return np.array([[9, 8.99] + [0] * 9])

    model = Model()
    model.threshold = 0.4
    assert model.predict("x").reason == "low_confidence"
