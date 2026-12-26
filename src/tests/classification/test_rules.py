import pytest

from models.enums.DocumentTypeEnum import KNOWN
from models.schemas.Classification import ClassificationDocument, Prediction
from services.classification.ClassificationService import ClassificationService
from services.classification.ExtractionRouter import get_extraction_route
from services.classification.providers.RuleClassifier import RuleClassifier
from services.classification.TextNormalizer import normalize


@pytest.fixture(scope="module")
def service():
    """Provide the default rule-based classification service.

    Returns:
        Service shared by the module's tests.
    """
    return ClassificationService()


def classify(service, text):
    """Classify a test document with a fixed private identifier.

    Args:
        service: Service under test.
        text: Input document text.

    Returns:
        Classification decision and evidence.
    """
    return service.classify(
        ClassificationDocument(document_id="private-id", full_text=text)
    )


@pytest.mark.parametrize(
    "label,en,ar",
    [
        ("invoice", "TAX INVOICE", "فَاتُـورَة ضريبية"),
        ("purchase_order", "Purchase order", "أمر شراء"),
        ("receipt", "Payment receipt", "إيصال دفع"),
        ("contract", "Employment Contract", "عقد عمل"),
        ("quotation", "Price quotation", "عرض أسعار"),
        ("delivery_note", "Packing slip", "إذن تسليم"),
        ("credit_note", "Credit Memo", "مذكرة دائنة"),
        ("bank_statement", "Account statement", "كشف حساب بنكي"),
        ("application_form", "Job application", "طلب توظيف"),
        ("report", "Financial report", "تقرير مالي"),
        ("correspondence", "Memorandum", "مذكرة رسمية"),
    ],
)
def test_bilingual(service, label, en, ar):
    """Verify English, Arabic and bilingual headings yield the same rule decision.

    Args:
        service: Rule service fixture.
        label: Expected document type.
        en: English heading.
        ar: Arabic heading.
    """
    for text in (en, ar, en + " / " + ar):
        result = classify(service, text)
        assert result.document_type == label
        assert result.confidence is None and result.matched_evidence
        assert not result.requires_review


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "إعلان بيع سيارة",
        "Boarding pass seat 4",
        "Please send the invoice tomorrow.",
        "VAT VAT VAT VAT",
        "Pro forma invoice\nInvoice number INV-123\nSubtotal VAT amount due",
        "Invoice\nContract",
        "Receipt\nPurchase Order",
        "فاتورة\nإيصال",
    ],
)
def test_unknown(service, text):
    """Verify unsupported, conflicting or insufficient evidence triggers review.

    Args:
        service: Rule service fixture.
        text: Text expected to yield an unknown classification.
    """
    result = classify(service, text)
    assert result.requires_review and result.extraction_route == "manual_review"
    assert result.document_type == "unknown"


def test_normalization_and_ocr(service):
    """Check Arabic normalization and OCR review without mutating the input.

    Args:
        service: Rule service fixture.
    """
    assert normalize(" إِجـمالي   ۰۱۲٣ ABC ") == "اجمالي 0123 abc"
    doc = ClassificationDocument(
        document_id="X",
        pages=[
            {"page_number": 2, "text": "Subtotal VAT"},
            {
                "page_number": 1,
                "text": "Tax Invoice",
                "ocr_confidence": 0.25,
                "boxes": [[1, 2]],
            },
        ],
    )
    before = doc.model_dump()
    result = service.classify(doc)
    assert (
        result.document_type == "invoice" and result.extraction_route == "manual_review"
    )
    assert result.reason == "ocr_review" and doc.model_dump() == before


def test_routing():
    """Verify extractor selection and manual review overrides for all known types."""
    for kind in KNOWN:
        assert get_extraction_route(kind) == f"{kind}_extractor"
        assert get_extraction_route(kind, True) == "manual_review"
    assert get_extraction_route("unsupported") == "manual_review"


@pytest.mark.parametrize(
    "label,text",
    [
        (
            "bank_statement",
            "رقم الحساب ٠٨٨٠\nرصيد أول المدة ٥٠٠\nمدين | دائن\nرصيد آخر المدة ٣٠٠",
        ),
        (
            "correspondence",
            "Subject: Invoice correction\nDear customer, please review the attached invoice.\nBest regards",
        ),
        ("quotation", "Quote No. QT-782\nUnit price 120\nValid until Friday"),
        (
            "invoice",
            "فاتورة ضريبية / Tax invoice\nPO number PO-489\nVAT 15\nAmount due 115",
        ),
        (
            "contract",
            "اتفق الطرفان\nالطرف الأول شركة ألف\nالطرف الثاني شركة باء\nتاريخ السريان ١٠ يناير",
        ),
        ("unknown", "مواعيد القطارات\nالمحطة التالية أسوان"),
        ("unknown", "Driver licence\nDate of birth 04/08/2001\nNational ID 0001"),
    ],
)
def test_field_patterns_and_references(service, label, text):
    """Check field patterns and distinguish document types from incidental references.

    Args:
        service: Rule service fixture.
        label: Expected document type.
        text: Document text under test.
    """
    assert classify(service, text).document_type == label


def test_fallback_and_conflict():
    """Verify only insufficient evidence reaches the fallback provider."""
    class Fallback:
        """Simulate a confident model decision after weak rule evidence."""
        method = "stub"
        version = "stub-v1"

        def predict(self, text):
            """Supply a fixed fallback prediction.

            Args:
                text: Document text ignored by the stub.

            Returns:
                Invoice prediction with probability 0.95.
            """
            return Prediction(KNOWN[0], "model_match", {KNOWN[0]: 0.95})

    service = ClassificationService(RuleClassifier(), Fallback())
    assert classify(service, "Invoice").classification_method == "rules"
    assert classify(service, "balance remaining").confidence == 0.95
    assert classify(service, "Invoice\nContract").requires_review
    assert classify(service, "Proforma invoice").requires_review


def test_evidence_and_private_logs(service, caplog):
    """Check decision logs omit private identifiers and matched evidence.

    Args:
        service: Rule service fixture.
        caplog: Captured classification logs.
    """
    with caplog.at_level("INFO", logger="docnexus.classification"):
        result = classify(
            service, "Credit note\nOriginal invoice INV-782\nRefund\nCredit amount"
        )
    assert result.document_type == "credit_note"
    assert "INV-782" not in caplog.text and "private-id" not in caplog.text
    assert "credit_note_extractor" in caplog.text
    assert classify(service, "Invoice number: INV-782").document_type == "invoice"
