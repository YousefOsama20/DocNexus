from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PublicNLPSettings(BaseModel):
    """Expose preprocessing switches without custom rules or application secrets."""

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
        """Reject unsafe evidence settings."""
        if not value:
            raise ValueError("Raw text and evidence mapping are required")
        return value


class NLPSettings(PublicNLPSettings):
    """Configure preprocessing for standalone and application use."""

    NLP_CUSTOM_PATTERNS: dict[str, str] = Field(default_factory=dict)
