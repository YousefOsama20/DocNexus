from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PublicNLPSettings(BaseModel):
    """Expose the preprocessing controls available to API clients.

    Attributes:
        NLP_PREPROCESSING_ENABLED: Enable the overall preprocessing pipeline.
        NLP_UNICODE_NORMALIZATION_ENABLED: Apply Unicode normalization.
        NLP_LANGUAGE_DETECTION_ENABLED: Detect language and script.
        NLP_WHITESPACE_NORMALIZATION_ENABLED: Normalize whitespace.
        NLP_LINE_RECONSTRUCTION_ENABLED: Reconstruct wrapped lines.
        NLP_HEADER_FOOTER_DETECTION_ENABLED: Identify recurring page margins.
        NLP_DIGIT_NORMALIZATION_ENABLED: Convert supported digits to ASCII.
        NLP_ARABIC_PROCESSING_ENABLED: Apply Arabic text processing.
        NLP_SENTENCE_SEGMENTATION_ENABLED: Identify sentence boundaries.
        NLP_PATTERN_DETECTION_ENABLED: Detect candidate business values.
        NLP_EVIDENCE_MAPPING_ENABLED: Retain source mappings, required.
        NLP_PRESERVE_RAW_TEXT: Retain original text, required.
        NLP_PRESERVE_PARAGRAPHS: Preserve paragraph breaks.
        NLP_PRESERVE_TABLE_STRUCTURE: Preserve tabular structure.
        NLP_ARABIC_REMOVE_DIACRITICS: Strip Arabic diacritics.
        NLP_ARABIC_REMOVE_TATWEEL: Strip Arabic elongation marks.
        NLP_UNICODE_NORMALIZATION_FORM: Unicode normalization form.
        NLP_LANGUAGE_MIN_CONFIDENCE: Minimum language detection confidence.
    """

    NLP_PREPROCESSING_ENABLED: bool = True
    NLP_UNICODE_NORMALIZATION_ENABLED: bool = True
    NLP_LANGUAGE_DETECTION_ENABLED: bool = True
    NLP_WHITESPACE_NORMALIZATION_ENABLED: bool = True
    NLP_LINE_RECONSTRUCTION_ENABLED: bool = True
    NLP_HEADER_FOOTER_DETECTION_ENABLED: bool = True
    NLP_DIGIT_NORMALIZATION_ENABLED: bool = True
    NLP_ARABIC_PROCESSING_ENABLED: bool = True
    NLP_SENTENCE_SEGMENTATION_ENABLED: bool = True
    NLP_PATTERN_DETECTION_ENABLED: bool = True
    NLP_EVIDENCE_MAPPING_ENABLED: bool = True
    NLP_PRESERVE_RAW_TEXT: bool = True
    NLP_PRESERVE_PARAGRAPHS: bool = True
    NLP_PRESERVE_TABLE_STRUCTURE: bool = True
    NLP_ARABIC_REMOVE_DIACRITICS: bool = False
    NLP_ARABIC_REMOVE_TATWEEL: bool = False
    NLP_UNICODE_NORMALIZATION_FORM: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFC"
    NLP_LANGUAGE_MIN_CONFIDENCE: float = Field(default=0.7, ge=0, le=1)

    @field_validator("NLP_PRESERVE_RAW_TEXT", "NLP_EVIDENCE_MAPPING_ENABLED")
    @classmethod
    def require_evidence(cls, value: bool) -> bool:
        """Enforce evidence retention for raw text and mappings.

        Args:
            value: Proposed value of either mandatory switch.

        Returns:
            The enabled flag.

        Raises:
            ValueError: If the switch is disabled.
        """
        if not value:
            raise ValueError("Raw text and evidence mapping are required")
        return value


class NLPSettings(PublicNLPSettings):
    """Extend public NLP settings with private pattern definitions.

    Attributes:
        NLP_CUSTOM_PATTERNS: Custom pattern names mapped to regular expressions.
    """

    NLP_CUSTOM_PATTERNS: dict[str, str] = Field(default_factory=dict)
