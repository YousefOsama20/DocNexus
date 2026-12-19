"""Compare OCR providers and preprocessing on a JSON manifest of labeled images."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from jiwer import cer, wer

from helpers.config import get_settings
from services.image_processing import ImagePreprocessor as filters
from services.image_processing.ImageGeometry import ImageGeometry
from services.image_processing.ImageLoader import ImageLoader
from services.image_processing.PreprocessingPipeline import PreprocessingPipeline
from services.ocr.OCRFactory import OCRFactory
from services.ocr.OCRService import reading_text


def _deskew(gray):
    """Correct an image when its estimated skew is at least half a degree.

    Args:
        gray: Grayscale image to inspect.

    Returns:
        The rotated image if corrected, otherwise the original array.
    """
    angle = ImageGeometry.estimate_skew(gray)
    return ImageGeometry.rotate(gray, angle)[0] if abs(angle) >= 0.5 else gray


def _variants(image, pipeline):
    """Produce candidate images for an OCR preprocessing benchmark.

    Args:
        image: Source image to evaluate.
        pipeline: Configured preprocessing pipeline used for the full-pipeline variant.

    Yields:
        Pairs of variant name and image array, beginning with the original image.
    """
    gray = filters.grayscale(image)
    yield "original", image
    yield "grayscale", gray
    yield "median", filters.median_filter(gray)
    yield "gaussian", filters.gaussian_filter(gray)
    yield "clahe", filters.apply_clahe(gray)
    yield "otsu", filters.otsu_threshold(gray)[0]
    yield "adaptive_threshold", filters.adaptive_threshold(gray)
    yield "deskew", _deskew(gray)
    yield "pipeline", pipeline.process(image).image


def save_overlay(image, blocks, path):
    """Write numbered OCR evidence polygons over a copy of an image.

    Args:
        image: Grayscale or BGR image in the same coordinate space as the blocks.
        blocks: Iterable of recognition blocks with polygon vertices in image pixels.
        path: Path receiving PNG bytes. Its parent directory must exist.

    Raises:
        ValueError: If OpenCV reports that PNG encoding failed.
        OSError: If the output file cannot be written.
    """
    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
    for index, block in enumerate(blocks, start=1):
        points = np.asarray(block.polygon).round().astype(np.int32)
        cv2.polylines(overlay, [points], True, (0, 110, 0), 2)
        x, y = points[0]
        cv2.putText(overlay, str(index), (x, max(12, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 110, 0), 1)
    success, png = cv2.imencode(".png", overlay)
    if not success:
        raise ValueError("Unable to encode OCR evidence overlay")
    path.write_bytes(png.tobytes())


def main():
    """Run the OCR benchmark using command-line arguments.

    Read a JSON manifest of labeled images, evaluate each provider and preprocessing
    variant, and emit one JSON record per comparison with character error rate, word
    error rate, and recognition time. Write numbered evidence overlays when requested.

    Raises:
        SystemExit: If argument parsing requests help or rejects the arguments.
        ValueError: If a manifest entry selects an unavailable page.
        OSError: If a required file cannot be read or an overlay cannot be written.

    Examples:
        python -m services.ocr.evaluate manifest.json --provider tesseract
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--provider", choices=("tesseract", "paddleocr"), action="append")
    parser.add_argument("--overlay-dir", type=Path)
    options = parser.parse_args()
    settings = get_settings().model_copy(update={"IMAGE_PREPROCESSING_ENABLED": True})
    pipeline = PreprocessingPipeline(settings)
    providers = {
        name: OCRFactory.create(name, settings)
        for name in dict.fromkeys(options.provider or [settings.OCR_PROVIDER])
    }
    samples = json.loads(options.manifest.read_text(encoding="utf-8-sig"))
    if options.overlay_dir:
        options.overlay_dir.mkdir(parents=True, exist_ok=True)
    for index, sample in enumerate(samples, start=1):
        path = options.manifest.parent / sample["image"]
        language = sample.get("language", settings.OCR_DEFAULT_LANGUAGE)
        page_number = sample.get("page_number", 1)
        pages = ImageLoader.load(str(path), settings)
        try:
            page = next((item for item in pages if item["page_number"] == page_number), None)
        finally:
            pages.close()
        if page is None:
            raise ValueError(f"{path} has no page {page_number}")
        for variant, image in _variants(page["image"], pipeline):
            for name, provider in providers.items():
                start = perf_counter()
                blocks = provider.recognize(image, language)
                elapsed = perf_counter() - start
                predicted = reading_text(blocks)
                if options.overlay_dir:
                    save_overlay(image, blocks, options.overlay_dir / f"{index}-{name}-{variant}.png")
                reference = " ".join(sample["text"].split())
                hypothesis = " ".join(predicted.split())
                print(json.dumps({
                    "sample": index, "language": language, "provider": name,
                    "preprocessing": variant, "cer": cer(reference, hypothesis),
                    "wer": wer(reference, hypothesis), "ocr_seconds": elapsed,
                }))


if __name__ == "__main__":
    main()
