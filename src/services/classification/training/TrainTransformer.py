"""Fine tune one multilingual checkpoint and select an epoch on validation only."""

import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from models.enums.DocumentTypeEnum import KNOWN
from services.classification.ClassificationService import ClassificationService
from services.classification.evaluate import evaluate
from services.classification.providers.TransformerClassifier import (
    TransformerClassifier,
)

MODELS = {
    "mbert": "google-bert/bert-base-multilingual-cased",
    "xlmr": "FacebookAI/xlm-roberta-base",
}


def fine_tune(
    train, validation, out, base, epochs=3, max_length=256, batch_size=4, lr=2e-5
):
    """Fine-tune a multilingual classifier and save the best validation epoch.

    Args:
        train: Labeled training samples covering every known type.
        validation: Held-out samples for calibration and model selection.
        out: New checkpoint directory.
        base: mbert, xlmr or a compatible pretrained checkpoint.
        epochs: Positive number of training passes.
        max_length: Window length of at least 16 tokens.
        batch_size: Positive number of windows per batch.
        lr: Positive AdamW learning rate.

    Returns:
        One-based epoch number selected by validation macro F1.

    Raises:
        ValueError: If training parameters or class coverage are invalid.
        FileExistsError: If the output directory exists.
        OSError: If model loading or artifact storage fails.

    Notes:
        Named checkpoints may trigger downloads. Use CUDA when available. Average
        gradients across each document's windows before clipping and updating.
        Recalibrate each epoch and record validation history.

    Examples:
        epoch = fine_tune(train, validation, "bert-v1", "mbert", epochs=2)
    """
    if epochs < 1 or lr <= 0:
        raise ValueError("Positive epoch count and learning rate required")
    set_seed(42)
    source = MODELS.get(base, base)
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(KNOWN),
        id2label={i: k.value for i, k in enumerate(KNOWN)},
        label2id={k.value: i for i, k in enumerate(KNOWN)},
        use_safetensors=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = TransformerClassifier(
        tokenizer, model, f"{Path(base).name}-v1", max_length, batch_size, device
    )
    samples = [row for row in train if row.label in KNOWN]
    if {r.label for r in samples} != set(KNOWN):
        raise ValueError("Every supported class must have training examples")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(samples)
        for row in samples:
            chunks = classifier.windows(row.text)
            count = len(chunks["input_ids"])
            optimizer.zero_grad(set_to_none=True)
            # Accumulate a document mean so longer inputs don't outweigh short ones.
            for i in range(0, count, batch_size):
                batch = {k: v[i : i + batch_size].to(device) for k, v in chunks.items()}
                n = len(batch["input_ids"])
                labels = torch.full(
                    (n,), KNOWN.index(row.label), device=device, dtype=torch.long
                )
                loss = model(**batch, labels=labels).loss
                (loss * n / count).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        classifier.calibrate(validation)
        metrics = evaluate(ClassificationService(classifier), validation)
        history.append(metrics)
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            selected = epoch
            classifier.save(out)
    (out / "validation.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "revision": getattr(model.config, "_commit_hash", None),
                "seed": 42,
                "learning_rate": lr,
                "device": device,
                "selected_epoch": selected,
                "epochs": history,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    return selected
