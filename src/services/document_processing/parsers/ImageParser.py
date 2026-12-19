from pathlib import Path

from langchain_core.documents import Document

from helpers.config import get_settings
from services.image_processing.ImageLoader import ImageLoader
from services.ocr.OCRService import OCRService


def load_image(file_path: str) -> list[Document]:
    """Load image frames and attach OCR evidence to each frame.

    Args:
        file_path: Path to a supported image file.

    Returns:
        One document per frame with extracted text, page numbering, dimensions, and OCR
        metadata in EXIF-oriented image pixels.

    Raises:
        OSError: If Pillow cannot open or decode the input.
        ValueError: If frame limits are exceeded or preprocessing rejects a transform.
    """
    settings = get_settings()
    service = OCRService(settings)
    documents = []
    for page in ImageLoader.load(file_path, settings):
        result = service.process_image(page["image"])
        documents.append(Document(
            page_content=result.raw_text,
            metadata={
                "source": file_path,
                "format": Path(file_path).suffix.lower().lstrip("."),
                "page_number": page["page_number"],
                "width": page["width"],
                "height": page["height"],
                "coordinate_space": "exif_oriented_image_pixels",
                **result.metadata(),
            },
        ))
    for document in documents:
        document.metadata["page_count"] = len(documents)
    return documents
