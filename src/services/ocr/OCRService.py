import logging
from collections import defaultdict
from dataclasses import asdict
from statistics import mean
from unicodedata import bidirectional

from helpers.config import get_settings
from models.schemas.OCRResult import OCRResult
from services.image_processing.PreprocessingPipeline import PreprocessingPipeline
from .OCRFactory import OCRFactory
from .providers.TesseractProvider import TesseractProvider


logger = logging.getLogger(f"docnexus.{__name__}")


def reading_text(blocks):
    """Assemble OCR blocks into lines in estimated reading order.

    Group word-level blocks by provider line identifiers, preserving input order within
    each line. Group other blocks by vertical overlap and order each row using its
    dominant Unicode text direction.

    Args:
        blocks: Sequence of OCR blocks. Word-level input must contain block_num,
            par_num, and line_num layout keys.

    Returns:
        Newline-separated lines, or an empty string when there are no blocks.

    Raises:
        KeyError: If a word block is missing a required layout identifier.
    """
    if not blocks:
        return ""
    if blocks[0].level == "word":
        lines = defaultdict(list)
        for block in blocks:
            key = tuple(block.layout[field] for field in ("block_num", "par_num", "line_num"))
            lines[key].append(block.text)
        return "\n".join(" ".join(words) for words in lines.values())

    rows = []
    for block in sorted(blocks, key=lambda item: item.bounding_box[1]):
        _, top, _, bottom = block.bounding_box
        if rows:
            _, row_top, _, row_bottom = rows[-1][0].bounding_box
            overlap = min(bottom, row_bottom) - max(top, row_top)
            if overlap > 0.5 * min(bottom - top, row_bottom - row_top):
                rows[-1].append(block)
                continue
        rows.append([block])
    lines = []
    for row in rows:
        directions = [
            bidirectional(char) for block in row for char in block.text
            if bidirectional(char) in {"L", "R", "AL"}
        ]
        rtl = sum(direction != "L" for direction in directions) > len(directions) / 2
        ordered = sorted(row, key=lambda block: block.bounding_box[0], reverse=rtl)
        lines.append(" ".join(block.text for block in ordered))
    return "\n".join(lines)


class OCRService:
    """Coordinate image preparation, OCR provider selection, and evidence mapping.

    Attributes:
        settings: Application OCR and preprocessing settings.
        pipeline: Preprocessing pipeline shared by recognition calls on this service.
    """
    def __init__(self, settings=None):
        """Initialize the OCR service and its preprocessing pipeline.

        Args:
            settings: Optional settings instance. If omitted, load application settings.
        """
        self.settings = settings or get_settings()
        self.pipeline = PreprocessingPipeline(self.settings)

    def process_image(self, image, language=None, detect_perspective=True, map_point=None):
        """Recognize text and return the selected output and all attempted evidence.

        Try each configured provider once until a nonempty result meets the
        mean-confidence threshold. After a low-confidence result with blocks, run the
        next provider on the original pixels. If every result falls below the threshold,
        retain the first nonempty result for review.

        Args:
            image: Grayscale or BGR input image.
            language: Language code or plus-separated selection of configured codes.
                Defaults to OCR_DEFAULT_LANGUAGE.
            detect_perspective: Whether to let preprocessing look for a document
                outline.
            map_point: Optional callable mapping a source pixel coordinate pair to the
                caller's target space.

        Returns:
            An OCRResult with selected text, evidence, quality metrics, and attempt
            records. When OCR is disabled, returns the default empty result.

        Raises:
            ValueError: If the language selection is unsupported or preprocessing
                rejects a transform.

        Notes:
            Provider initialization and recognition exceptions are logged and saved as
            attempt error types. Errors from preprocessing and coordinate mapping can
            propagate.

        Examples:
            Run English OCR on an image loaded with ImageLoader.
            result = OCRService().process_image(page["image"], language="en")
        """
        settings = self.settings
        if not settings.OCR_ENABLED:
            return OCRResult()
        language = language or settings.OCR_DEFAULT_LANGUAGE
        if any(code not in settings.OCR_SUPPORTED_LANGUAGES for code in language.split("+")):
            raise ValueError(f"Unsupported OCR language: {language}")

        orientation = TesseractProvider(settings).orientation if settings.IMAGE_ORIENTATION_DETECTION_ENABLED else None
        processed = self.pipeline.process(image, orientation, detect_perspective)
        result = OCRResult(quality=processed.quality, operations=processed.operations)
        providers = dict.fromkeys(filter(None, (settings.OCR_PROVIDER, settings.OCR_FALLBACK_PROVIDER)))
        for index, provider_name in enumerate(providers):
            # Retry using the original image when the primary preprocessing
            # removed useful detail. Keep coordinate provenance for each attempt.
            use_original = index > 0 and bool(result.blocks)
            candidate_image = image if use_original else processed.image
            try:
                provider = OCRFactory.create(provider_name, settings)
                blocks = provider.recognize(candidate_image, language)
            except Exception as error:
                logger.warning("OCR provider failed provider=%s error=%s", provider_name, type(error).__name__)
                result.attempts.append({"provider": provider_name, "error": type(error).__name__})
                continue
            for block in blocks:
                if not use_original:
                    block.polygon = processed.mapper.to_original(block.polygon)
                if map_point is not None:
                    block.polygon = [map_point(point) for point in block.polygon]
            text = reading_text(blocks)
            confidence = mean(block.confidence for block in blocks) if blocks else 0.0
            accepted = bool(blocks) and confidence >= settings.OCR_MIN_CONFIDENCE
            operations = [] if use_original else processed.operations
            result.attempts.append({
                "provider": provider_name, "confidence": confidence, "accepted": accepted,
                "text": text, "blocks": [asdict(block) for block in blocks], "operations": operations,
            })
            if accepted or (blocks and not result.blocks):
                result.provider = provider_name
                result.blocks = blocks
                result.raw_text = text
                result.operations = operations
                result.needs_review = not accepted
            if accepted:
                logger.debug(
                    "OCR result accepted provider=%s blocks=%d confidence=%.3f",
                    provider_name, len(blocks), confidence,
                )
                break
        else:
            logger.warning(
                "OCR result requires review provider=%s blocks=%d attempts=%d",
                result.provider, len(result.blocks), len(result.attempts),
            )
        return result
