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


def orientation_for_reading(blocks):
    """Infer a reading rotation from Paddle text-line orientation votes.

    Args:
        blocks: Recognition blocks with layout labels and bounding boxes.

    Returns:
        Rotation in degrees, defaulting to zero for insufficient agreement.

    Notes:
        Require at least two votes, 80 percent coverage and 80 percent agreement.
    """
    votes = []
    for block in blocks:
        label = block.layout.get("textline_orientation")
        if label not in {0, 1}:
            continue
        x0, y0, x1, y1 = block.bounding_box
        vertical = y1 - y0 > 1.5 * (x1 - x0)
        votes.append((90 if label == 0 else 270) if vertical else (180 if label else 0))
    if len(votes) < 2 or len(votes) < 0.8 * len(blocks):
        return 0
    winner = max(set(votes), key=votes.count)
    return winner if votes.count(winner) >= 0.8 * len(votes) else 0


def reading_box(block, orientation):
    """Rotate a bounding box for sorting without changing its polygon.

    Args:
        block: Recognition block in image coordinates.
        orientation: Reading rotation in degrees.

    Returns:
        Four sorting coordinates in minimum x, minimum y, maximum x, maximum y order.
    """
    x0, y0, x1, y1 = block.bounding_box
    if orientation == 90:
        return [y0, -x1, y1, -x0]
    if orientation == 270:
        return [-y1, x0, -y0, x1]
    if orientation == 180:
        return [-x1, -y1, -x0, -y0]
    return [x0, y0, x1, y1]


def reading_rows(blocks):
    """Group recognition blocks into reading order.

    Args:
        blocks: Blocks with recorded reading indices, word layout or line geometry.

    Returns:
        Ordered rows of blocks.

    Raises:
        KeyError: If required reading or word layout indices are absent.
        ValueError: If a required polygon is empty or malformed.

    Notes:
        Prefer recorded order, then provider word groups. For line blocks, group by
        vertical overlap and sort horizontally according to the majority of strong
        directional characters.
    """
    if not blocks:
        return []
    if all("reading_line" in block.layout for block in blocks):
        rows = defaultdict(list)
        for block in sorted(blocks, key=lambda item: item.layout["reading_index"]):
            rows[block.layout["reading_line"]].append(block)
        return list(rows.values())
    if blocks[0].level == "word":
        lines = defaultdict(list)
        for block in blocks:
            key = tuple(block.layout[field] for field in ("block_num", "par_num", "line_num"))
            lines[key].append(block)
        return list(lines.values())
    orientation = orientation_for_reading(blocks)
    boxes = {id(block): reading_box(block, orientation) for block in blocks}
    rows = []
    for block in sorted(blocks, key=lambda item: boxes[id(item)][1]):
        _, top, _, bottom = boxes[id(block)]
        if rows:
            _, row_top, _, row_bottom = boxes[id(rows[-1][0])]
            overlap = min(bottom, row_bottom) - max(top, row_top)
            if overlap > 0.5 * min(bottom - top, row_bottom - row_top):
                rows[-1].append(block)
                continue
        rows.append([block])
    for row in rows:
        directions = [
            bidirectional(char) for block in row for char in block.text
            if bidirectional(char) in {"L", "R", "AL"}
        ]
        rtl = sum(direction != "L" for direction in directions) > len(directions) / 2
        row.sort(key=lambda block: boxes[id(block)][0], reverse=rtl)
    return rows


def reading_text(blocks):
    """Assemble recognized text in reading order.

    Args:
        blocks: Recognition blocks with layout or geometry.

    Returns:
        Space-separated blocks joined by newlines between rows.

    Raises:
        KeyError: If required layout indices are absent.
        ValueError: If a required polygon is empty or malformed.
    """
    return "\n".join(" ".join(block.text for block in row) for row in reading_rows(blocks))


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
            # Determine reading order before mapping polygons back onto rotated pages.
            rows = reading_rows(blocks)
            blocks = []
            for line, row in enumerate(rows):
                for block in row:
                    block.layout.update(reading_line=line, reading_index=len(blocks))
                    blocks.append(block)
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
