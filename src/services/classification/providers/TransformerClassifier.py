"""Optional multilingual classifier. No model downloads during API startup."""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models.enums.DocumentTypeEnum import KNOWN
from services.classification.Confidence import CalibratedClassifier


class TransformerClassifier(CalibratedClassifier):
    """Classify long documents by averaging Transformer window scores.

    Attributes:
        tokenizer: Tokenizer that supports overflow windows.
        model: Sequence classification network.
        device: Inference device.
        version: Checkpoint identifier.
        max_length: Padded window length in tokens.
        batch_size: Maximum windows per forward pass.
    """
    method = "transformer"

    def __init__(
        self, tokenizer, model, version, max_length=256, batch_size=4, device="cpu"
    ):
        """Configure a sequence classifier and move it to the selected device.

        Args:
            tokenizer: Tokenizer supporting overlapping windows.
            model: Model with one output per known type.
            version: Checkpoint identifier.
            max_length: Window length of at least 16 tokens.
            batch_size: Positive number of windows per batch.
            device: PyTorch device name.

        Raises:
            ValueError: If the window length, batch size or output count is invalid.
        """
        self.tokenizer = tokenizer
        self.model = model.to(device)
        self.device = device
        self.version = version
        self.max_length = max_length
        self.batch_size = batch_size
        if max_length < 16 or batch_size < 1 or model.config.num_labels != len(KNOWN):
            raise ValueError("Invalid window size, batch size or label count")

    def windows(self, text):
        """Tokenize a document into padded windows with one-quarter overlap.

        Args:
            text: Complete input text.

        Returns:
            PyTorch model inputs indexed by window, excluding the overflow-to-sample
            mapping.
        """
        chunks = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            stride=self.max_length // 4,
            return_overflowing_tokens=True,
            padding="max_length",
            return_tensors="pt",
        )
        chunks.pop("overflow_to_sample_mapping", None)
        return chunks

    @torch.inference_mode()
    def logits(self, texts):
        """Average inference logits across windows for each document.

        Args:
            texts: Nonempty batch of document texts.

        Returns:
            NumPy array with one row per document and one column per known label.

        Raises:
            ValueError: If the batch is empty.
        """
        self.model.eval()
        outputs = []
        for text in texts:
            chunks = self.windows(text)
            parts = []
            for i in range(0, len(chunks["input_ids"]), self.batch_size):
                batch = {
                    k: v[i : i + self.batch_size].to(self.device)
                    for k, v in chunks.items()
                }
                parts.append(self.model(**batch).logits.cpu())
            outputs.append(torch.cat(parts).mean(dim=0).numpy())
        return np.stack(outputs)

    def save(self, out):
        """Save safe model weights, tokenizer files and classification settings.

        Args:
            out: Checkpoint directory to create or update.

        Raises:
            OSError: If checkpoint files cannot be written.
        """
        out = Path(out)
        self.model.save_pretrained(out, safe_serialization=True)
        self.tokenizer.save_pretrained(out)
        (out / "classification.json").write_text(
            json.dumps(
                {
                    **self.settings(),
                    "max_length": self.max_length,
                    "batch_size": self.batch_size,
                    "labels": list(KNOWN),
                },
                indent=2,
            ),
            encoding="utf8",
        )

    @classmethod
    def load(cls, path):
        """Load a local Transformer checkpoint for CPU inference.

        Args:
            path: Directory containing safetensors, tokenizer and classification.json.

        Returns:
            Classifier with restored calibration and window settings.

        Raises:
            ValueError: If the label order or model dimensions differ from the expected
                configuration.
            OSError: If checkpoint files cannot be read.
        """
        settings = json.loads(
            (Path(path) / "classification.json").read_text(encoding="utf8")
        )
        if settings.pop("labels") != list(KNOWN):
            raise ValueError("Checkpoint labels differ from DocNexus")
        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, use_fast=True
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        )
        params = {k: settings.pop(k) for k in ("version", "max_length", "batch_size")}
        classifier = cls(tokenizer, model, **params)
        for key in ("threshold", "temperature", "margin"):
            setattr(classifier, key, settings[key])
        return classifier
