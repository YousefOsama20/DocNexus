from concurrent.futures import ThreadPoolExecutor, TimeoutError
from functools import lru_cache
from threading import Lock

import cv2

from models.schemas.OCRBlock import OCRBlock
from ..BaseOCRProvider import BaseOCRProvider


_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paddle-ocr")
_slot = Lock()


@lru_cache(maxsize=1)
def _model(language, version, device, textline_orientation):
    """Build and cache the most recently used PaddleOCR pipeline.

    Select PP-OCRv5 mobile models for the configured model family and recognized
    language selections. Disable whole-page geometry changes to preserve polygon
    coordinates.

    Args:
        language: Single PaddleOCR language selection.
        version: PaddleOCR model family.
        device: Inference device identifier.
        textline_orientation: Whether to classify text line orientation.

    Returns:
        A configured PaddleOCR inference pipeline.

    Raises:
        ImportError: If PaddleOCR is unavailable.

    Notes:
        Initial construction can download model weights.
    """
    from paddleocr import PaddleOCR

    options = {}
    if version == "PP-OCRv5":
        options["text_detection_model_name"] = "PP-OCRv5_mobile_det"
        if language == "en":
            options["text_recognition_model_name"] = "en_PP-OCRv5_mobile_rec"
        elif language == "ar":
            options["text_recognition_model_name"] = "arabic_PP-OCRv5_mobile_rec"
    if not options:
        options.update(lang=language, ocr_version=version)
    return PaddleOCR(
        **options, device=device, enable_mkldnn=False, cpu_threads=2,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=textline_orientation,
    )


def _recognize(image, language, version, device, textline_orientation):
    """Run PaddleOCR inference and convert predictions to line blocks.

    Args:
        image: Grayscale or BGR input image.
        language: Single PaddleOCR language selection.
        version: PaddleOCR model family.
        device: Inference device identifier.
        textline_orientation: Whether to classify text line orientation.

    Returns:
        Nonempty line-level recognition blocks with confidence and polygons in input
        pixels.
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    model = _model(language, version, device, textline_orientation)
    blocks = []
    for page in model.predict(image):
        angles = page.get("textline_orientation_angles")
        aligned_angles = angles is not None and len(angles) == len(page["rec_texts"])
        for index, (value, score, polygon) in enumerate(zip(
            page["rec_texts"], page["rec_scores"], page["rec_polys"],
        )):
            if value.strip():
                layout = {}
                if aligned_angles and int(angles[index]) in {0, 1}:
                    layout["textline_orientation"] = int(angles[index])
                blocks.append(OCRBlock(value.strip(), polygon.tolist(), float(score), "line", layout))
    return blocks


class PaddleOCRProvider(BaseOCRProvider):
    """Wrap PaddleOCR inference with one worker and one active request per process.

    Attributes:
        settings: Model, device, orientation, and timeout configuration.
    """
    def __init__(self, settings):
        """Store the settings used for lazy model initialization and inference.

        Args:
            settings: Application settings for PaddleOCR.
        """
        self.settings = settings

    def recognize(self, image, language):
        """Recognize a single-language image on the shared inference worker.

        Args:
            image: Grayscale or BGR input image.
            language: One language code accepted by PaddleOCR.

        Returns:
            Line-level text blocks with polygons in input pixels.

        Raises:
            ValueError: If the language contains multiple codes or Paddle document
                orientation or unwarping is enabled.
            TimeoutError: If the worker is busy or the inference wait exceeds the
                configured timeout.
            ImportError: If PaddleOCR is unavailable.

        Notes:
            After a wait timeout, the worker remains occupied until the ongoing
            inference finishes.
        """
        settings = self.settings
        if "+" in language:
            raise ValueError("Combined languages require the Tesseract provider")
        if settings.PADDLE_USE_DOC_UNWARPING or settings.PADDLE_USE_DOC_ORIENTATION:
            raise ValueError("Paddle page transforms require coordinate mapping")
        if not _slot.acquire(blocking=False):
            raise TimeoutError("PaddleOCR is busy")
        try:
            future = _executor.submit(
                _recognize, image, language, settings.PADDLE_OCR_VERSION,
                settings.OCR_DEVICE, settings.PADDLE_USE_TEXTLINE_ORIENTATION,
            )
        except BaseException:
            _slot.release()
            raise
        future.add_done_callback(lambda _: _slot.release())
        return future.result(timeout=settings.OCR_TIMEOUT_SECONDS)
