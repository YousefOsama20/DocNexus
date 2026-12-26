from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from models.enums.DocumentTypeEnum import DocumentTypeEnum
from models.schemas.PreprocessedDocument import PreprocessedDocument


class ClassificationPage(BaseModel):
    """Represent a record supplied to the classifier.

    Attributes:
        page_number: Positive record number.
        text: Text in reading order.
        ocr_confidence: Optional recognition confidence between zero and one.
    """
    model_config = ConfigDict(extra="allow")
    page_number: int = Field(ge=1)
    text: str = ""
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)


class ClassificationDocument(BaseModel):
    """Represent a complete classification input.

    Attributes:
        document_id: Nonempty source identifier.
        filename: Optional original filename.
        language: Language hint, if known.
        page_count: Optional upper bound on page numbers.
        full_text: Text that takes precedence over individual pages when nonblank.
        needs_ocr_review: Whether recognition requires review.
        contains_attachments: Whether the input contains attachments.
        pages: Records with unique page numbers.
    """
    model_config = ConfigDict(extra="allow")
    document_id: str = Field(min_length=1)
    filename: str | None = None
    language: str | None = None
    page_count: int | None = Field(default=None, ge=0)
    full_text: str = ""
    needs_ocr_review: bool = False
    contains_attachments: bool = False
    pages: list[ClassificationPage] = Field(default_factory=list)

    @classmethod
    def from_phase2(cls, source: PreprocessedDocument) -> Self:
        # Loader records (e.g. email attachments) can share a physical page number.
        """Adapt preprocessing output to the classification contract.

        Args:
            source: Document with ordered loader records.

        Returns:
            Classification input with sequential record numbers, original page metadata
            and review flags.

        Raises:
            ValidationError: If the source identifier is empty.

        Notes:
            Use raw text when present and normalized text otherwise. Retain physical
            page numbers as source_page because attachments may share a page number.
        """
        return cls(
            document_id=source.document_id,
            language=source.language.code,
            contains_attachments=any(
                "attachment_filename" in p.metadata for p in source.pages
            ),
            pages=[
                ClassificationPage(
                    page_number=i,
                    text=p.raw_text or p.normalized_text,
                    source_page=p.page_number,
                    metadata=p.metadata,
                )
                for i, p in enumerate(source.pages, 1)
            ],
            needs_ocr_review=any(
                p.metadata.get("needs_ocr_review") for p in source.pages
            ),
        )

    @model_validator(mode="after")
    def check_pages(self) -> Self:
        """Check uniqueness and the optional upper bound of page numbers.

        Returns:
            The validated document.

        Raises:
            ValueError: If a number repeats or exceeds page_count.
        """
        numbers = [p.page_number for p in self.pages]
        if len(numbers) != len(set(numbers)) or (
            self.page_count is not None and max(numbers, default=0) > self.page_count
        ):
            raise ValueError("Duplicate or out-of-range page number")
        return self

    @property
    def text(self) -> str:
        """Resolve the text to classify.

        Returns:
            Nonblank full text or page text joined by newlines in ascending page order.
        """
        if self.full_text.strip():
            return self.full_text
        return "\n".join(
            p.text for p in sorted(self.pages, key=lambda p: p.page_number)
        )


class ClassificationResult(BaseModel):
    """Report an immutable classification decision and extraction route.

    Attributes:
        document_id: Source identifier.
        language: Supplied or inferred language.
        document_type: Predicted business type or unknown.
        confidence: Selected model probability, if available.
        model_version: Version of the deciding provider.
        classification_method: Provider method identifier.
        extraction_route: Extractor name or manual_review.
        requires_review: Whether manual intervention is required.
        reason: Decision or review reason code.
        processing_time_ms: Elapsed classification time in milliseconds.
        matched_evidence: Matched rule descriptions.
        rule_scores: Weighted totals by document type.
        alternative_predictions: Probabilities for labels other than the selected type.
    """
    model_config = ConfigDict(frozen=True)
    document_id: str
    language: str
    document_type: DocumentTypeEnum
    confidence: float | None = Field(ge=0, le=1)
    model_version: str
    classification_method: str
    extraction_route: str
    requires_review: bool
    reason: str
    processing_time_ms: float
    matched_evidence: list[str]
    rule_scores: dict[DocumentTypeEnum, int]
    alternative_predictions: dict[DocumentTypeEnum, float]


class ClassificationSample(BaseModel):
    """Represent a labeled example for training or evaluation.

    Attributes:
        document_id: Nonempty document identifier.
        text: Nonblank document text.
        label: Expected type, including unknown.
        language: Arabic, English or mixed language code.
        template: Layout identifier used for grouping.
        supplier: Optional vendor identifier used for grouping.
        synthetic: Whether the example was generated.
    """
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    label: DocumentTypeEnum
    language: Literal["ar", "en", "mixed"]
    template: str = Field(min_length=1)
    supplier: str | None = Field(default=None, min_length=1)
    synthetic: bool = False


@dataclass
class Prediction:
    """Carry a provider's decision and supporting signals.

    Attributes:
        label: Selected type or unknown.
        reason: Decision reason code.
        probabilities: Model probabilities by class.
        scores: Rule totals by class.
        evidence: Descriptions of matched signals.
    """
    label: DocumentTypeEnum = DocumentTypeEnum.UNKNOWN
    reason: str = "insufficient_evidence"
    probabilities: dict[DocumentTypeEnum, float] = field(default_factory=dict)
    scores: dict[DocumentTypeEnum, int] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
