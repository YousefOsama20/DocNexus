"""Measure final routing decisions, including rejected and unsupported inputs."""

from time import perf_counter

import numpy as np
import psutil
from sklearn.metrics import classification_report, confusion_matrix

from models.enums.DocumentTypeEnum import DocumentTypeEnum as DocumentType
from models.schemas.Classification import ClassificationDocument as Document

LABELS = [k.value for k in DocumentType]


def metrics(pairs):
    """Summarize classification outcomes across the full label set.

    Args:
        pairs: Nonempty sequence of expected and predicted label pairs.

    Returns:
        Counts, accuracy, macro F1, unknown recall, per-class metrics and a confusion
        matrix in label order.

    Raises:
        ValueError: If the sequence is empty or cannot be unpacked into two columns.
    """
    y, pred = zip(*pairs)
    report = classification_report(
        y, pred, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "count": len(pairs),
        "accuracy": float(np.mean(np.equal(y, pred))),
        "macro_f1": report["macro avg"]["f1-score"],
        "unknown_recall": report["unknown"]["recall"],
        "per_class": {k: report[k] for k in LABELS},
        "labels": LABELS,
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
    }


def evaluate(service, rows):
    """Evaluate final routing decisions on labeled documents.

    Args:
        service: Classification service to measure.
        rows: Nonempty collection of labeled samples.

    Returns:
        Overall and per-language metrics, review rate, accepted-model calibration error,
        latency percentiles and maximum sampled process RSS.

    Raises:
        ValueError: If there are no label pairs to score.

    Notes:
        Count review decisions as unknown. Compute calibration error over ten confidence
        bins for accepted predictions with probabilities. Sample memory after each
        classification.
    """
    process = psutil.Process()
    rss = process.memory_info().rss
    pairs = []
    by_language = {}
    times = []
    accepted = []
    for row in rows:
        doc = Document(
            document_id=row.document_id, full_text=row.text, language=row.language
        )
        start = perf_counter()
        result = service.classify(doc)
        times.append((perf_counter() - start) * 1000)
        rss = max(rss, process.memory_info().rss)
        pair = (
            row.label.value,
            "unknown" if result.requires_review else result.document_type.value,
        )
        pairs.append(pair)
        by_language.setdefault(row.language, []).append(pair)
        if not result.requires_review and result.confidence is not None:
            accepted.append((result.confidence, int(pair[0] == pair[1])))
    error = 0
    for b in range(10):
        scores = [p - c for p, c in accepted if min(9, int(p * 10)) == b]
        error += abs(sum(scores))
    return {
        **metrics(pairs),
        "synthetic": any(r.synthetic for r in rows),
        "by_language": {k: metrics(v) for k, v in by_language.items()},
        "review_rate": sum(p == "unknown" for _, p in pairs) / len(pairs),
        "accepted_model_ece": error / len(accepted) if accepted else None,
        "accepted_model_count": len(accepted),
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "max_sampled_process_rss_mib": rss / 2**20,
    }
