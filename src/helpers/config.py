from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


from .NLPSettings import NLPSettings


class Settings(BaseSettings, NLPSettings):

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
    )

    APP_NAME: str
    APP_VERSION: str

    FILE_ALLOWED_TYPES: list = Field(
        validation_alias=AliasChoices("FILE_ALLOWED_TYPES", "FILE_UPLOAD_TYPES"),
    )
    FILE_MAX_SIZE: int
    FILE_DEFAULT_CHUNK_SIZE: int

    IMAGE_PREPROCESSING_ENABLED: bool = True
    IMAGE_MAX_PIXELS: int = Field(default=20_000_000, gt=0)
    IMAGE_BLUR_THRESHOLD: float = 100.0
    IMAGE_CONTRAST_THRESHOLD: float = 40.0
    IMAGE_DESKEW_ENABLED: bool = True
    IMAGE_PERSPECTIVE_CORRECTION_ENABLED: bool = True
    IMAGE_ORIENTATION_DETECTION_ENABLED: bool = False

    PDF_RENDER_DPI: int = Field(default=300, gt=0)
    PDF_MAX_OCR_PAGES: int = Field(default=100, gt=0)

    OCR_ENABLED: bool = False
    OCR_PROVIDER: str = "paddleocr"
    OCR_FALLBACK_PROVIDER: str = "tesseract"
    OCR_DEFAULT_LANGUAGE: str = "en"
    OCR_SUPPORTED_LANGUAGES: list[str] = ["en", "ar"]
    OCR_DEVICE: str = "cpu"
    OCR_MIN_CONFIDENCE: float = Field(default=0.75, ge=0, le=1)
    OCR_TIMEOUT_SECONDS: int = Field(default=60, gt=0)

    TESSERACT_CMD: str | None = None
    TESSERACT_LANGUAGES: str | None = None
    TESSERACT_OEM: int = 3
    TESSERACT_PSM: int = 3

    PADDLE_OCR_VERSION: str = "PP-OCRv5"
    PADDLE_USE_DOC_ORIENTATION: bool = False
    PADDLE_USE_DOC_UNWARPING: bool = False
    PADDLE_USE_TEXTLINE_ORIENTATION: bool = True


def get_settings():
    """Create a fresh settings instance from the configured sources.

    Returns:
        The validated application settings.

    Raises:
        ValidationError: If required values are missing or fail validation.
    """
    return Settings()
