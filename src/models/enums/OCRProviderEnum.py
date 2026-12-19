from enum import Enum


class OCRProviderEnum(str, Enum):
    """Enumerate provider identifiers accepted by the OCR factory."""
    PADDLEOCR = "paddleocr"
    TESSERACT = "tesseract"
