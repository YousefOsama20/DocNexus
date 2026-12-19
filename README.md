# DocNexus

## NLP preprocessing

Phase 2D processes native and OCR text before chunking. See the [pipeline guide](src/services/nlp_preprocessing/README.md) for configuration, evidence tracing and a [structured example](src/services/nlp_preprocessing/example.json).

## Image and PDF OCR

Install the API and image-processing dependencies with `python -m pip install -r src/requirements.txt`. For PaddleOCR, install `src/requirements-paddle.txt` in an environment with a compatible PaddlePaddle wheel. The base install supports Tesseract on its own.

To enable OCR, set `OCR_ENABLED=True` in `src/.env` and select `OCR_PROVIDER`. Tesseract requires its executable on PATH or configured in `TESSERACT_CMD`. Install the `eng` and `ara` language data for English and Arabic. Set `OCR_DEFAULT_LANGUAGE` to `en`, `ar`, or `en+ar`. For mixed pages, use Tesseract and leave `TESSERACT_LANGUAGES` unset to select language data from that setting. Install `osd` if you enable page orientation detection. PaddleOCR uses PP-OCRv5 mobile models by default. Its page orientation and unwarping options must be disabled to keep evidence coordinates valid.

PNG, JPEG, TIFF and PDF use the existing processing endpoint. Image coordinates are measured after EXIF orientation. PDF OCR polygons use the same unrotated point coordinates as native text blocks. The response includes confidence, preprocessing operations, provider attempts and a review flag. PaddleOCR permits one inference at a time per process. Its timeout releases the request while the active inference finishes in the background.

## Evaluate OCR

From `src`, run `python -m services.ocr.evaluate manifest.json --provider tesseract --overlay-dir overlays`. Repeat `--provider` to compare both engines. The manifest is a JSON array with image paths relative to the manifest, reference transcriptions, and optional language and page numbers.

```json
[
  {"image": "samples/invoice.png", "text": "Invoice 123", "language": "en"}
]
```

The command emits one JSON record per image, provider, and preprocessing variant with CER, WER and OCR latency. The optional PNG overlays number the recognized regions in each variant's pixel coordinates. Use separate labeled samples to tune thresholds and to measure final accuracy.
