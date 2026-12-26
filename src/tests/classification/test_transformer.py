"""End-to-end CPU smoke tests of both architectures with local random weights."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("transformers")
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
    XLMRobertaConfig,
    XLMRobertaForSequenceClassification,
)

from models.enums.DocumentTypeEnum import KNOWN
from services.classification.ClassifierFactory import registry
from services.classification.providers.TransformerClassifier import (
    TransformerClassifier,
)
from services.classification.training.Demo import samples
from services.classification.training.TrainTransformer import fine_tune


@pytest.mark.parametrize(
    "config,model",
    [
        (BertConfig, BertForSequenceClassification),
        (XLMRobertaConfig, XLMRobertaForSequenceClassification),
    ],
)
def test_local_checkpoint(tmp_path, config, model):
    """Exercise local fine-tuning, windowed inference and checkpoint loading.

    Args:
        tmp_path: Temporary directory for tokenizer and model files.
        config: Transformer configuration class.
        model: Sequence classification model class.
    """
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ninvoice\namount\norder\nreport\n",
        encoding="utf8",
    )
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    base = tmp_path / "base"
    tokenizer.save_pretrained(base)
    model(
        config(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            intermediate_size=32,
            max_position_embeddings=64,
            num_labels=len(KNOWN),
        )
    ).save_pretrained(base)
    rows = samples()
    out = tmp_path / "checkpoint"
    fine_tune(
        rows[:36:3],
        rows[36:72:3],
        out,
        str(base),
        epochs=1,
        max_length=24,
        batch_size=2,
    )
    provider = TransformerClassifier.load(out)
    text = "invoice " * 100
    assert len(provider.windows(text)["input_ids"]) > 2
    assert sum(provider.predict(text).probabilities.values()) == pytest.approx(
        1, abs=1e-5
    )
    assert len(registry(transformer=out).providers) == 2
