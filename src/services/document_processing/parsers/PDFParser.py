import logging

from ..Tables import pdf_tables
import math
import unicodedata
from threading import Lock

import numpy as np
import pymupdf
from langchain_core.documents import Document

from helpers.config import get_settings
from services.ocr.OCRService import OCRService, reading_text


logger = logging.getLogger(f"docnexus.{__name__}")
_pdf_lock = Lock()


def _render_page(page, settings):
    """Rasterize a PDF page and provide an inverse coordinate mapping.

    Args:
        page: Open PyMuPDF page to render.
        settings: Settings supplying target DPI and the raster pixel limit.

    Returns:
        A pair containing the contiguous BGR image and a callable mapping raster points
        to unrotated PDF points.

    Raises:
        ValueError: If the configured pixel limit is invalid when the raster needs to be
            reduced.
    """
    scale = settings.PDF_RENDER_DPI / 72
    pixel_limit = settings.IMAGE_MAX_PIXELS
    scale = min(scale, math.sqrt(pixel_limit / page.rect.get_area()))
    while math.ceil(page.rect.width * scale) * math.ceil(page.rect.height * scale) > pixel_limit:
        if pixel_limit < 1:
            raise ValueError("Invalid PDF image pixel limit")
        scale *= 0.95
    matrix = pymupdf.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
    image = np.frombuffer(pixmap.samples_mv, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
    inverse = ~matrix
    derotation = page.derotation_matrix
    offset = pixmap.x, pixmap.y

    def to_pdf_point(point):
        """Map a raster point back to the original PDF page axes.

        Args:
            point: Two-element pixel position relative to the raster origin.

        Returns:
            A two-element list of unrotated PDF coordinates in points.
        """
        x, y = point
        mapped = pymupdf.Point(x + offset[0], y + offset[1]) * inverse * derotation
        return [mapped.x, mapped.y]

    return np.ascontiguousarray(image[:, :, ::-1]), to_pdf_point


def _tokens(text):
    """Normalize text for duplicate matching.

    Args:
        text: Native PDF text or OCR text to tokenize.

    Returns:
        Whitespace-separated tokens after NFC normalization and case folding.
    """
    return unicodedata.normalize("NFC", text).casefold().split()


def _covered_by_native(ocr_block, native_blocks):
    """Detect an OCR block duplicated by native PDF text.

    Args:
        ocr_block: OCR evidence with a bounding box in unrotated PDF points.
        native_blocks: Native block dictionaries with text and bounding boxes in the
            same space.

    Returns:
        True if a native block overlaps at least half the OCR box area and contains its
        token sequence contiguously.
    """
    box = pymupdf.Rect(ocr_block.bounding_box)
    area = box.get_area()
    tokens = _tokens(ocr_block.text)
    if not area or not tokens:
        return False
    for native in native_blocks:
        intersection = (box & pymupdf.Rect(native["bounding_box"])).get_area()
        if intersection / area < 0.5:
            continue
        native_tokens = _tokens(native["text"])
        if any(native_tokens[i:i + len(tokens)] == tokens for i in range(len(native_tokens))):
            return True
    return False


def load_pdf(file_path: str) -> list[Document]:
    """Extract native text and optionally supplement scanned or hybrid pages with OCR.

    Serialize PDF access with a process-local lock. Attempt OCR on pages with empty
    native text or embedded images up to the configured page limit. Append recognized
    text after removing spatial and textual duplicates of native blocks.

    Args:
        file_path: Path to the PDF file.

    Returns:
        One document per page containing the page text, native blocks, dimensions, and
        OCR metadata when applicable.

    Raises:
        FileNotFoundError: If PyMuPDF cannot locate the input file.
        pymupdf.FileDataError: If PyMuPDF cannot open the input as a document.

    Notes:
        Evidence polygons from OCR use unrotated PDF points even when the rendered page
        is rotated.
    """
    settings = get_settings()
    service = OCRService(settings)
    documents = []
    attempted_pages = 0
    with _pdf_lock, pymupdf.open(file_path) as pdf:
        if pdf.needs_pass:
            raise ValueError('Password protected PDF')
        for page_number, page in enumerate(pdf, start=1):
            logger.debug("Reading PDF page=%d pages=%d", page_number, len(pdf))
            text = page.get_text("text", sort=True)
            blocks = [
                {"text": block[4], "bounding_box": list(block[:4])}
                for block in page.get_text("blocks")
                if block[6] == 0
            ]
            needs_ocr = not text.strip() or bool(page.get_image_info())
            metadata = {
                "source": file_path,
                "format": "pdf",
                "page_number": page_number,
                "page_count": len(pdf),
                "width": page.rect.width,
                "height": page.rect.height,
                "text_blocks": blocks,
                "extracted_tables": pdf_tables(page) if text.strip() else [],
                "table_coordinate_space": "unrotated_pdf_points",
                "document_metadata": pdf.metadata,
                "needs_ocr_review": needs_ocr,
            }
            if settings.OCR_ENABLED and needs_ocr:
                if attempted_pages >= settings.PDF_MAX_OCR_PAGES:
                    metadata["ocr_status"] = "page_limit"
                else:
                    attempted_pages += 1
                    image, map_point = _render_page(page, settings)
                    result = service.process_image(image, detect_perspective=False, map_point=map_point)
                    result.blocks = [block for block in result.blocks if not _covered_by_native(block, blocks)]
                    result.raw_text = reading_text(result.blocks)
                    metadata.update(result.metadata())
                    metadata["coordinate_space"] = "unrotated_pdf_points"
                    if result.raw_text:
                        text = "\n".join(filter(None, (text.rstrip(), result.raw_text)))

            documents.append(Document(page_content=text, metadata=metadata))

    return documents
