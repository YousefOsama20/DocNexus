import unicodedata

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from controllers.ProcessController import ProcessController
from helpers.NLPSettings import NLPSettings
from models.schemas.OCRBlock import OCRBlock
from models.schemas.OCRResult import OCRResult
from models.schemas.PreprocessedDocument import Page
from services.nlp_preprocessing.EvidenceMapper import EvidenceMapper
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline
from services.nlp_preprocessing.UnicodeNormalizer import UnicodeNormalizer


def process(text: str, metadata: dict | None = None, **options: object) -> Page:
    """Process one record with isolated NLP defaults.

    Args:
        text: Text to annotate.
        metadata: Optional loader metadata.
        **options: NLP settings overrides.

    Returns:
        Annotated page for the demo document.
    """
    pipeline = NLPPreprocessingPipeline(NLPSettings(**options))
    return pipeline.process([Document(page_content=text, metadata=metadata or {})], "demo").pages[0]


@pytest.mark.parametrize("form", ["NFC", "NFD", "NFKC", "NFKD"])
def test_unicode(form: str) -> None:
    """Check Unicode normalization and preservation of ambiguous evidence.

    Args:
        form: Canonical or compatibility normalization form.
    """
    raw = "e\u0301 ½ ﬃ é"
    page = process(raw, NLP_UNICODE_NORMALIZATION_FORM=form)
    assert page.normalized_text == unicodedata.normalize(form, raw)
    assert page.raw_text == raw
    assert any(m.ambiguous for m in page.mappings)


@pytest.mark.parametrize("text,code", [
    ("", "und"), ("X", "und"), ("123", "und"), ("Hello world", "en"),
    ("فاتورة الدفع", "ar"), ("Payment فاتورة", "mul"), ("Bonjour monde", "fr"),
])
def test_language(text: str, code: str) -> None:
    """Check language detection for short, mixed and multilingual inputs.

    Args:
        text: Text under test.
        code: Expected language code.
    """
    assert process(text).language.code == code


def test_arabic() -> None:
    """Preserve logical order, negation and financial punctuation."""
    raw = "Payment Status: Not Paid\n\n\u200fﻻ فَـاتورة، INV-٢٠٢٦-۰۰۱ −١٬٢٣٤٫٥٠ ريال ≥ ٣ kg"
    page = process(raw, NLP_ARABIC_REMOVE_DIACRITICS=True, NLP_ARABIC_REMOVE_TATWEEL=True)
    assert page.normalized_text == "Payment Status: Not Paid\n\n\u200fلا فاتورة، INV-2026-001 −1٬234٫50 ريال ≥ 3 kg"
    assert page.bidi_controls == [raw.index("\u200f")]
    assert "phone" not in {p.type for p in page.patterns}
    assert {"Arabic", "Latin"} == set(page.language.scripts)
    assert len(page.paragraphs) == 2
    assert page.trace(page.normalized_text.index("لا"), page.normalized_text.index("لا")+2)[0].ambiguous
    assert process(page.normalized_text).normalized_text == page.normalized_text


def test_candidates() -> None:
    """Check sentence offsets and non-destructive business candidate detection."""
    raw = ("Dr. Ali paid $12.50 on 2026-03-14T10:12:32Z. Email a.b@example.com or "
           "visit https://example.org/a.b. هل تم الدفع؟\n\n"
           "INV-123 PO-99 SKU-X3 Tracking: ABC123 +20 123456789 BR:19")
    page = process(raw, NLP_CUSTOM_PATTERNS={"branch": r"BR:\d+"})
    assert len(page.sentences) == 4
    assert {p.type for p in page.patterns} >= {
        "email", "url", "currency", "timestamp", "invoice", "purchase_order",
        "sku", "tracking", "phone", "branch",
    }
    for s in page.sentences + page.patterns + page.paragraphs:
        assert raw[s.start:s.end] == s.value
        assert s.block_ids


def test_layout() -> None:
    """Join aligned OCR lines and keep separate columns apart."""
    blocks = [OCRBlock("The invoice is", [[0, 0], [80, 10]], .94, "line"),
              OCRBlock("due today.", [[0, 12], [70, 23]], .92, "line")]
    raw = "The invoice is\ndue today."
    result = OCRResult(provider="test", raw_text=raw, blocks=blocks)
    page = process(raw, result.metadata())
    assert page.normalized_text == "The invoice is due today."
    assert len(page.sentences[0].block_ids) == 2
    assert page.blocks[1].metadata["confidence"] == .92
    assert page.blocks[0].metadata["polygon"] == blocks[0].polygon
    blocks[1].polygon = [[200, 12], [270, 23]]
    assert process(raw, result.metadata()).normalized_text == raw


def test_prose() -> None:
    """Preserve tables, indentation, compounds and paragraph boundaries."""
    raw = "  This  is\u00a0a\r\nbroken line.\r\n\r\ninforma-\ntion and well-\nknown INV-123"
    page = process(raw)
    assert page.normalized_text == "  This is a broken line.\n\ninformation and well-known INV-123"
    assert len(page.sentences[0].block_ids) == 2
    assert process("a  b\tc\n1  2\t3", {"type": "table"}).normalized_text == "a  b\tc\n1  2\t3"
    assert process("INV-\n123").normalized_text == "INV-\n123"


def test_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify header and page-number detection without changing loader records.

    Args:
        monkeypatch: Fixture for substituting native page records.
    """
    docs = [Document(page_content=f"Company\nPayment  {n}\nصفحة {n}", metadata={"page_number": n})
            for n in (1, 2, 3)]
    controller = object.__new__(ProcessController)
    controller.app_settings = NLPSettings()
    monkeypatch.setattr(controller, "get_file_content", lambda file_id: docs)
    result = controller.preprocess_file("demo.pdf")
    assert result.document_id == "demo.pdf"
    for page in result.pages:
        assert page.blocks[0].role == "header"
        assert page.blocks[-1].role == "page_number"
        assert page.raw_text == docs[page.page_number-1].page_content


def test_switches_and_errors(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Check evidence safeguards and error propagation without logging contents.

    Args:
        monkeypatch: Fixture for injecting a pattern detection failure.
        caplog: Captured preprocessing logs.
    """
    with pytest.raises(TypeError):
        EvidenceMapper(None)
    with pytest.raises(ValueError):
        UnicodeNormalizer("invalid")
    for option in ({"NLP_PRESERVE_RAW_TEXT": False}, {"NLP_EVIDENCE_MAPPING_ENABLED": False},
                   {"NLP_LANGUAGE_MIN_CONFIDENCE": 2}):
        with pytest.raises(ValidationError):
            NLPSettings(**option)
    assert process("٣", NLP_DIGIT_NORMALIZATION_ENABLED=False).normalized_text == "٣"
    assert not process("INV-٣", NLP_PREPROCESSING_ENABLED=False).patterns
    pipeline = NLPPreprocessingPipeline(NLPSettings())

    def fail(text: str) -> None:
        """Simulate a component failure containing sensitive text.

        Args:
            text: Text used as the exception message.

        Raises:
            RuntimeError: Always, to check log redaction.
        """
        raise RuntimeError(text)

    monkeypatch.setattr(pipeline.patterns, "detect", fail)
    with pytest.raises(RuntimeError):
        pipeline.process([Document(page_content="secret-value")], "demo")
    assert "secret-value" not in caplog.text


def test_native_evidence() -> None:
    """Resolve reordered, repeated and partially covered native PDF content."""
    raw = "abc\nabc\nExtra INV-١٢\nend"
    blocks = [{"text": "end", "bounding_box": [1, 5, 8, 10]},
              {"text": "abc", "bounding_box": [1, 1, 8, 3]}]
    page = process(raw, {"text_blocks": blocks})
    assert page.blocks[-1].raw_text == "end"
    assert any(b.ambiguous and b.raw_text == "abc" for b in page.blocks)
    invoice = next(p for p in page.patterns if p.type == "invoice")
    assert invoice.block_ids
    mapping = page.trace(invoice.start, invoice.end)
    assert raw[mapping[0].raw_start:mapping[-1].raw_end] == "INV-١٢"
    assert all(b.role is None for b in page.blocks)


def test_profiles() -> None:
    """Check deterministic language scoring outside domain vocabulary."""
    raw = "Сегодня утром сотрудники отправили новые документы в главный офис."
    assert process(raw).language.code == "ru"
    assert process(raw).language == process(raw).language


def test_deleted_evidence() -> None:
    """Track removed trailing decorations and split sentence references."""
    page = process("Hello. World.ـ", NLP_ARABIC_REMOVE_TATWEEL=True)
    assert page.mappings[-1].start == page.mappings[-1].end == len(page.normalized_text)
    assert page.mappings[-1].raw_end == len(page.raw_text)
    assert page.sentences[0].block_ids == page.sentences[1].block_ids


@pytest.mark.parametrize("raw", ["Name\tCity\nAli\tCairo", "Name  City\nAli   Cairo"])
def test_unlabelled_columns(raw: str) -> None:
    """Preserve aligned two-column rows without explicit table metadata.

    Args:
        raw: Tab-separated or space-aligned input.
    """
    assert process(raw).normalized_text == raw


def test_business_labels() -> None:
    """Keep the identifier following English and Arabic label qualifiers."""
    page = process("Invoice No. A-12\nأمر شراء رقم ١٢٣\nhttps://example.org؟")
    assert [p.value for p in page.patterns] == [
        "Invoice No. A-12", "أمر شراء رقم 123", "https://example.org"
    ]
    assert page.sentences[0].value.startswith("Invoice No. A-12")
    assert process("A").language.code == "und"


def test_word_evidence() -> None:
    """Trace repeated OCR tokens and classify complete margin lines."""
    from services.ocr.OCRService import reading_text

    docs = []
    for number in (1, 2):
        blocks = [
            OCRBlock(word, [[i * 20, j * 12], [i * 20 + 18, j * 12 + 10]], .95, "word",
                     {"block_num": 1, "par_num": j, "line_num": 1, "word_num": i})
            for j, line in enumerate(["Company Report", "Paid. Paid.", f"Page {number}"])
            for i, word in enumerate(line.split())
        ]
        result = OCRResult(provider="test", raw_text=reading_text(blocks), blocks=blocks)
        docs.append(Document(page_content=result.raw_text,
                             metadata={**result.metadata(), "page_number": number}))
    for page in NLPPreprocessingPipeline(NLPSettings()).process(docs, "ocr").pages:
        assert [b.role for b in page.blocks] == [
            "header", "header", None, None, "page_number", "page_number"
        ]
        assert all(not b.ambiguous for b in page.blocks)
        assert page.blocks[2].end < page.blocks[3].start
        assert page.sentences[1].block_ids == [page.blocks[3].block_id]
