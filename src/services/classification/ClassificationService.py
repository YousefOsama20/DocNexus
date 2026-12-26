import json
import logging
from time import perf_counter

from models.enums.DocumentTypeEnum import DocumentTypeEnum as DocumentType
from models.schemas.Classification import ClassificationDocument as Document
from models.schemas.Classification import ClassificationResult as Result
from models.schemas.Classification import Prediction
from services.classification.BaseClassifier import BaseClassifier
from services.classification.ExtractionRouter import get_extraction_route
from services.classification.providers.RuleClassifier import RuleClassifier
from services.classification.TextNormalizer import language, normalize

logger = logging.getLogger("docnexus.classification")


class ClassificationService:
    """Coordinate ordered classification providers and enforce review rules.

    Attributes:
        providers: Classifiers in evaluation order.
        min_ocr: Minimum acceptable page OCR confidence.
    """
    def __init__(self, *providers: BaseClassifier, min_ocr: float = 0.6):
        """Configure the provider chain and OCR review threshold.

        Args:
            *providers: Providers to try in order, defaulting to the rule classifier.
            min_ocr: Inclusive confidence cutoff between zero and one.

        Raises:
            ValueError: If the OCR threshold is outside the unit interval.
        """
        if not 0 <= min_ocr <= 1:
            raise ValueError("Invalid OCR threshold")
        self.providers = providers or (RuleClassifier(),)
        self.min_ocr = min_ocr

    def classify_phase2(self, source):
        """Classify a preprocessing result in loader order.

        Args:
            source: Structured document from the NLP pipeline.

        Returns:
            Decision with attachment and OCR review flags applied.
        """
        return self.classify(Document.from_phase2(source))

    def classify(self, doc: Document) -> Result:
        """Select a document type and route it for extraction or review.

        Args:
            doc: Complete document with text, language and optional recognition
                evidence.

        Returns:
            Classification result with provider version, accumulated evidence, scores
            and timing.

        Raises:
            ValidationError: If the provider output violates the result schema.

        Notes:
            Skip providers for empty text and attachment bundles. Stop at the first
            known label or a conflict, ambiguity or unsupported format. Low OCR
            confidence forces review even for a known label. Log the decision without
            text, document ID or matched evidence. Provider exceptions propagate to the
            caller.

        Examples:
            doc = Document(document_id="example", full_text="Tax Invoice")
            result = ClassificationService().classify(doc)
        """
        start = perf_counter()
        text = doc.text
        pred = Prediction(reason="empty_text")
        provider = self.providers[0]
        scores = {}
        evidence = []
        if doc.contains_attachments:
            pred = Prediction(reason="multiple_documents")
        elif normalize(text):
            for provider in self.providers:
                pred = provider.predict(text)
                scores.update(pred.scores)
                evidence.extend(pred.evidence)
                if pred.label != DocumentType.UNKNOWN or pred.reason in (
                    "conflicting_headings",
                    "ambiguous",
                    "unsupported",
                ):
                    break
        unsafe = doc.needs_ocr_review or any(
            p.ocr_confidence is not None and p.ocr_confidence < self.min_ocr
            for p in doc.pages
        )
        review = unsafe or pred.label == DocumentType.UNKNOWN
        result = Result(
            document_id=doc.document_id,
            language=doc.language
            if doc.language not in (None, "und")
            else language(text),
            document_type=pred.label,
            confidence=pred.probabilities.get(pred.label)
            if pred.label != DocumentType.UNKNOWN
            else None,
            model_version=provider.version,
            classification_method=provider.method,
            extraction_route=get_extraction_route(pred.label, review),
            requires_review=review,
            reason="ocr_review" if unsafe else pred.reason,
            matched_evidence=evidence,
            rule_scores=scores,
            alternative_predictions={
                key: value
                for key, value in pred.probabilities.items()
                if key != pred.label
            },
            processing_time_ms=round((perf_counter() - start) * 1000, 3),
        )
        logger.info(
            json.dumps(
                result.model_dump(
                    exclude={
                        "document_id",
                        "matched_evidence",
                        "rule_scores",
                        "alternative_predictions",
                        "language",
                    }
                )
            )
        )
        return result
