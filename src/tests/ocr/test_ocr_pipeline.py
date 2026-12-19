import cv2
import numpy as np
from PIL import Image
import pymupdf
import pytest

from helpers.config import Settings
from models.schemas.OCRBlock import OCRBlock
from services.document_processing.ParserFactory import get_parser
from services.document_processing.parsers import ImageParser, PDFParser
from services.image_processing.ImageGeometry import ImageGeometry
from services.image_processing.PreprocessingPipeline import PreprocessingPipeline
from services.ocr.OCRService import OCRService
from services.ocr.providers.TesseractProvider import TesseractProvider


@pytest.fixture
def settings():
    """Provide settings for OCR tests with geometric detection disabled.

    Returns:
        Validated application settings with OCR enabled and dotenv loading disabled.
    """
    return Settings(
        _env_file=None, APP_NAME="test", APP_VERSION="1", FILE_ALLOWED_TYPES=[],
        FILE_MAX_SIZE=10, FILE_DEFAULT_CHUNK_SIZE=512, OCR_ENABLED=True,
        IMAGE_DESKEW_ENABLED=False, IMAGE_PERSPECTIVE_CORRECTION_ENABLED=False,
    )


def test_image_parser_maps_coordinates_and_preserves_tiff_pages(tmp_path, settings, monkeypatch):
    """Verify that TIFF frame numbers and source-space evidence survive preprocessing.

    Args:
        tmp_path: Temporary directory for the two-frame TIFF.
        settings: OCR settings fixture for parser configuration.
        monkeypatch: Fixture used to replace settings lookup and PaddleOCR inference.
    """
    path = tmp_path / "document.tiff"
    page = Image.new("RGB", (400, 500), "white")
    page.save(path, save_all=True, append_images=[page])
    monkeypatch.setattr(ImageParser, "get_settings", lambda: settings)

    def recognize(self, image, language):
        """Simulate a line detected on the resized TIFF image.

        Args:
            image: Preprocessed frame whose dimensions are checked.
            language: Language passed by the OCR service. Unused by this test double.

        Returns:
            A fixed OCR block in resized image coordinates.
        """
        assert image.shape == (1000, 800)
        return [OCRBlock("Invoice", [[20.5, 40.5], [80.5, 40.5], [80.5, 80.5], [20.5, 80.5]], 0.9, "line")]

    monkeypatch.setattr("services.ocr.providers.PaddleOCRProvider.PaddleOCRProvider.recognize", recognize)
    documents = get_parser(str(path)).load()
    assert [doc.metadata["page_number"] for doc in documents] == [1, 2]
    assert all(doc.page_content == "Invoice" for doc in documents)
    assert documents[0].metadata["ocr_blocks"][0]["bounding_box"] == pytest.approx([10, 20, 40, 40])


def test_fallback_accepts_usable_text_and_keeps_attempts(settings, monkeypatch):
    """Verify that a confident fallback is selected and both attempts are retained.

    Args:
        settings: OCR settings fixture used to disable preprocessing and select the
            fallback.
        monkeypatch: Fixture used to replace both recognition methods.
    """
    settings.IMAGE_PREPROCESSING_ENABLED = False
    settings.OCR_FALLBACK_PROVIDER = "tesseract"

    def low_confidence(self, image, language):
        """Simulate a primary OCR result below the acceptance threshold.

        Args:
            image: Recognition input. Unused by this test double.
            language: Requested recognition language. Unused by this test double.

        Returns:
            A list containing one low-confidence text block.
        """
        return [OCRBlock("low", [[0, 0], [10, 0], [10, 10], [0, 10]], 0.1, "line")]

    def fallback(self, image, language):
        """Simulate accepted Arabic text from the fallback provider.

        Args:
            image: Recognition input. Unused by this test double.
            language: Requested recognition language. Unused by this test double.

        Returns:
            A list containing one high-confidence Arabic text block.
        """
        return [OCRBlock("فاتورة", [[0, 0], [10, 0], [10, 10], [0, 10]], 0.95, "line")]

    monkeypatch.setattr("services.ocr.providers.PaddleOCRProvider.PaddleOCRProvider.recognize", low_confidence)
    monkeypatch.setattr(TesseractProvider, "recognize", fallback)
    result = OCRService(settings).process_image(np.full((90, 90), 255, dtype=np.uint8), language="ar")
    assert result.raw_text == "فاتورة"
    assert result.provider == "tesseract"
    assert result.needs_review is False
    assert [attempt["accepted"] for attempt in result.attempts] == [False, True]


def test_pdf_coordinates_and_hybrid_duplicate_removal(tmp_path, settings, monkeypatch):
    """Verify rotation-aware OCR mapping, hybrid deduplication, and page limits.

    Args:
        tmp_path: Temporary directory for the rotated hybrid PDF.
        settings: OCR settings fixture used to set raster DPI and the page limit.
        monkeypatch: Fixture used to replace application settings lookup and OCR.
    """
    path = tmp_path / "hybrid.pdf"
    _, encoded = cv2.imencode(".png", np.full((50, 50), 255, dtype=np.uint8))
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=200, height=300)
        page.set_rotation(90)
        page.insert_text((20, 30), "Invoice 123")
        page.insert_image(pymupdf.Rect(20, 50, 120, 150), stream=encoded.tobytes())
        pdf.new_page()
        pdf.save(path)

    settings.PDF_RENDER_DPI = 144
    settings.PDF_MAX_OCR_PAGES = 1
    monkeypatch.setattr(PDFParser, "get_settings", lambda: settings)

    def recognize(self, image, detect_perspective, map_point):
        """Simulate OCR on the rotated raster and map the evidence back to PDF points.

        Args:
            image: Rendered page whose raster dimensions are checked.
            detect_perspective: Perspective detection flag passed by the parser. Unused
                by this test double.
            map_point: Callback that maps raster coordinates to unrotated PDF points.

        Returns:
            An OCRResult containing a native duplicate and a separate line.
        """
        from models.schemas.OCRResult import OCRResult

        assert image.shape[:2] == (400, 600)
        blocks = [
            OCRBlock("Invoice 123", [map_point(point) for point in [[536, 40], [536, 160], [570, 160], [570, 40]]], 0.9, "line"),
            OCRBlock("Tax 30", [map_point(point) for point in [[400, 40], [400, 80], [420, 80], [420, 40]]], 0.9, "line"),
        ]
        return OCRResult(provider="mock", blocks=blocks, needs_review=False)

    monkeypatch.setattr(OCRService, "process_image", recognize)
    hybrid, skipped = PDFParser.load_pdf(str(path))
    assert hybrid.page_content == "Invoice 123\nTax 30"
    assert hybrid.metadata["ocr_blocks"][0]["bounding_box"] == pytest.approx([20, 90, 40, 100])
    assert skipped.metadata["ocr_status"] == "page_limit"


def test_orientation_transform_matches_rotated_pixels(settings):
    """Verify clockwise orientation correction and inverse pixel mapping.

    Args:
        settings: OCR settings fixture used to enable orientation correction and limit
            resizing.
    """
    settings.IMAGE_ORIENTATION_DETECTION_ENABLED = True
    settings.IMAGE_MAX_PIXELS = 12
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    rotated, _ = ImageGeometry.rotate(image, -90)
    result = PreprocessingPipeline(settings).process(image, orientation=lambda _: 90)
    assert np.array_equal(rotated, cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
    assert result.mapper.to_original([[2, 0]])[0] == pytest.approx([0, 0])
