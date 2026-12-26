"""Prepare group-disjoint JSONL splits for supervised evaluation."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from models.enums.DocumentTypeEnum import KNOWN
from models.enums.DocumentTypeEnum import DocumentTypeEnum as DocumentType
from models.schemas.Classification import ClassificationDocument
from models.schemas.Classification import ClassificationSample as Sample
from models.schemas.PreprocessedDocument import PreprocessedDocument
from services.classification.TextNormalizer import normalize


def collect(folder, out):
    """Create a labeling queue from preprocessing exports or completed jobs.

    Args:
        folder: Directory of JSON exports.
        out: New JSONL file for manual labeling.

    Returns:
        Number of exported documents.

    Raises:
        ValueError: If no exports exist or a result is invalid, empty or contains
            attachments.
        FileExistsError: If the queue already exists.

    Notes:
        Leave label, supplier and template unset. Map mul to mixed and leave
        unrecognized languages unset.
    """
    paths = sorted(Path(folder).glob("*.json"))
    if not paths:
        raise ValueError("No JSON exports found")
    queue = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if "result" in record:
            record = record["result"]
        if not record:
            raise ValueError(f"Missing processing result in {path.name}")
        source = PreprocessedDocument.model_validate(record.get("document", record))
        doc = ClassificationDocument.from_phase2(source)
        if doc.contains_attachments or not normalize(doc.text):
            raise ValueError(f"Expected one nonempty document in {path.name}")
        queue.append(
            {
                "document_id": doc.document_id,
                "text": doc.text,
                "language": {"mul": "mixed", "ar": "ar", "en": "en"}.get(doc.language),
                "label": None,
                "supplier": None,
                "template": None,
            }
        )
    with Path(out).open("x", encoding="utf8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in queue)
    return len(queue)


def read(path):
    """Read and validate labeled JSONL records.

    Args:
        path: UTF-8 file with an optional byte-order mark.

    Returns:
        Samples in file order, skipping blank lines.

    Raises:
        ValidationError: If a nonblank line fails sample validation.
        OSError: If the file cannot be read.
    """
    return [
        Sample.model_validate_json(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write(path, rows):
    """Write labeled samples as UTF-8 JSON lines, replacing any existing file.

    Args:
        path: Destination path.
        rows: Samples to serialize in order.

    Raises:
        OSError: If the file cannot be written.
    """
    Path(path).write_text(
        "".join(r.model_dump_json() + "\n" for r in rows), encoding="utf8"
    )


def groups(rows):
    """Group related samples transitively before splitting.

    Args:
        rows: Nonempty sequence of labeled samples.

    Returns:
        Representative row index for each sample in input order.

    Raises:
        ValueError: If identical normalized text has conflicting labels or the
            vectorizer has no vocabulary.

    Notes:
        Join shared suppliers, templates and digit-masked text. Also join character
        TF-IDF neighbors within cosine distance 0.08.
    """
    parent = list(range(len(rows)))

    def root(i):
        """Find a group's representative and compress the search path.

        Args:
            i: Row index in the parent array.

        Returns:
            Root row index.
        """
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lookup = {}
    clean = []
    seen = {}
    for i, r in enumerate(rows):
        text = normalize(r.text)
        if seen.setdefault(text, r.label) != r.label:
            raise ValueError("Conflicting labels on duplicate text")
        clean.append(re.sub(r"\d+", "#", text))
        for key, value in (
            ("supplier", r.supplier),
            ("template", r.template),
            ("masked", clean[-1]),
        ):
            if value:
                parent[root(i)] = root(lookup.setdefault((key, normalize(value)), i))
    features = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(
        clean
    )
    nn = NearestNeighbors(metric="cosine", radius=0.08).fit(features)
    for start in range(0, len(rows), 256):
        for i, neighbors in enumerate(
            nn.radius_neighbors(features[start : start + 256], return_distance=False),
            start,
        ):
            for j in neighbors:
                parent[root(i)] = root(int(j))
    return [root(i) for i in range(len(rows))]


def partition(rows):
    """Build disjoint training, validation and test partitions.

    Args:
        rows: Labeled samples with unique IDs and independent groups.

    Returns:
        Dictionary of sample lists keyed by train, validation and test.

    Raises:
        ValueError: If IDs repeat, text is empty, labels conflict or groups cannot
            satisfy class coverage.

    Notes:
        Group before removing exact normalized copies so duplicates still link related
        records. Target a 60/20/20 split. Require every known type in each split and
        unknowns in validation and test.
    """
    if len({r.document_id for r in rows}) != len(rows):
        raise ValueError("Repeated document_id")
    if not rows or any(not normalize(r.text) for r in rows):
        raise ValueError("Missing document text")
    ids = groups(rows)
    # Remove exact copies after connecting their suppliers and templates.
    keep = {}
    for i, r in enumerate(rows):
        keep.setdefault(normalize(r.text), i)
    subset = list(keep.values())
    rows = [rows[i] for i in subset]
    ids = np.array([ids[i] for i in subset])

    def split(indices, fraction):
        """Choose a seeded group split that balances class and language coverage.

        Args:
            indices: Candidate row indices.
            fraction: Target fraction of groups for the second subset.

        Returns:
            Two arrays of original indices for the retained and held-out subsets.

        Raises:
            ValueError: If fewer than two independent groups remain.
        """
        best = None
        cost = float("inf")
        groups = ids[indices]
        if len(set(groups)) < 2:
            raise ValueError("Need more independent supplier/template groups")
        matrix = np.array(
            [
                [r.label == k for k in DocumentType]
                + [r.language == lang for lang in ("en", "ar", "mixed")]
                for r in rows
            ],
            dtype=int,
        )[indices]
        totals = matrix.sum(axis=0)
        for a, b in GroupShuffleSplit(
            n_splits=400, test_size=fraction, random_state=42
        ).split(indices, groups=groups):
            counts = matrix[b].sum(axis=0)
            score = np.mean(
                abs(counts / np.maximum(totals, 1) - fraction)
            ) + 10 * np.sum(((counts == 0) | (counts == totals)) & (totals > 0))
            if score < cost:
                cost, best = score, (indices[a], indices[b])
        return best

    remainder, test = split(np.arange(len(rows)), 0.2)
    train, val = split(remainder, 0.25)
    partitions = {
        name: [rows[i] for i in indices]
        for name, indices in zip(("train", "validation", "test"), (train, val, test))
    }
    for name, part in partitions.items():
        missing = set(KNOWN if name == "train" else DocumentType) - {
            r.label for r in part
        }
        if missing:
            raise ValueError(
                f"More independent groups required for {name}: {sorted(missing)}"
            )
    return partitions


def digest(path):
    """Hash a complete file for split integrity checks.

    Args:
        path: Path of the split file.

    Returns:
        Hexadecimal SHA-256 digest.

    Raises:
        OSError: If the file cannot be read.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(rows, out):
    """Write grouped splits and a checksum manifest to a new directory.

    Args:
        rows: Labeled samples to partition.
        out: Output directory that must be absent.

    Returns:
        Manifest with split counts, digests, synthetic flag and duplicate count.

    Raises:
        ValueError: If the samples cannot be partitioned.
        FileExistsError: If the destination exists.
        OSError: If the files cannot be written.

    Examples:
        manifest = prepare(read("labels.jsonl"), "dataset-v1")
        test_rows = load_split("dataset-v1", "test")
    """
    parts = partition(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, part in parts.items():
        path = out / f"{name}.jsonl"
        write(path, part)
        manifest[name] = {"sha256": digest(path), "count": len(part)}
    manifest.update(
        synthetic=any(r.synthetic for r in rows),
        duplicates_removed=len(rows) - sum(map(len, parts.values())),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def load_split(folder, name):
    """Verify and load a prepared split.

    Args:
        folder: Directory containing the manifest and JSONL files.
        name: Manifest key such as validation.

    Returns:
        Validated samples in file order.

    Raises:
        ValueError: If the checksum differs or sample validation fails.
        KeyError: If the split is absent from the manifest.
        OSError: If a required file cannot be read.
    """
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    path = folder / f"{name}.jsonl"
    if digest(path) != manifest[name]["sha256"]:
        raise ValueError(f"Modified {name} split")
    return read(path)
