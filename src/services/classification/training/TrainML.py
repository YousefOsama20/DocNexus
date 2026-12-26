import json
from pathlib import Path

import sklearn

from services.classification.ClassificationService import ClassificationService
from services.classification.evaluate import evaluate
from services.classification.providers.MLClassifier import MLClassifier


def train_models(train, validation, out):
    """Train nine TF-IDF candidates and save the strongest validation result.

    Args:
        train: Training samples covering all known types.
        validation: Held-out labeled examples including unknowns.
        out: New artifact directory.

    Returns:
        Version identifier of the selected model.

    Raises:
        FileExistsError: If the destination exists.
        ValueError: If training or evaluation data is invalid.
        OSError: If artifacts cannot be written.

    Notes:
        Rank by macro F1 and then unknown recall, keeping the first candidate on ties.
        Write selected.joblib and validation.json.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    runs = {}
    best = None
    best_score = (-1, -1)
    for algorithm in ("logreg", "svm", "nb"):
        for features in ("word", "char", "both"):
            model = MLClassifier(algorithm, features).fit(train, validation)
            metrics = evaluate(ClassificationService(model), validation)
            runs[model.version] = {**model.settings(), "metrics": metrics}
            score = (metrics["macro_f1"], metrics["unknown_recall"])
            if score > best_score:
                best, best_score = model, score
    best.save(out / "selected.joblib")
    report = {
        "sklearn": sklearn.__version__,
        "synthetic": any(r.synthetic for r in train + validation),
        "selected": best.version,
        "validation": runs,
    }
    (out / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return best.version
