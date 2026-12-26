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


## Ingestion and processing jobs

Uploads now validate the actual payload and declared format before committing it to project storage. Empty, damaged, mismatched and password-protected files return HTTP 400 with a validation signal. Password-protected documents must be unlocked before uploading. SHA-256 duplicate detection is scoped to the project. The upload response includes the existing `file_id`, the SHA-256 digest, and a `duplicate` flag. Use `GET /api/v1/data/documents/{project_id}/{file_id}` for persisted metadata for new uploads.

The synchronous `POST /api/v1/data/process/{project_id}` still returns document chunks. The job API returns structured NLP evidence, table metadata and chunks in a persistent processing result.

- `POST /api/v1/data/jobs/{project_id}` with `{"file_id":"...","chunk_size":100,"overlap_size":20}` creates or retrieves an idempotent job.
- `GET /api/v1/data/jobs/{project_id}/{job_id}` reads its status, attempt count, most recent completed checkpoint and result.
- `POST /api/v1/data/jobs/{project_id}/{job_id}/retry` retries failures and can resume a job interrupted by worker loss.

The project-local SQLite databases retain the document catalog, job state and intermediate artifacts. Processing checkpoints are committed independently after parsing and NLP preprocessing. Job identity uses the file digest, configuration and chunk options. Job execution uses an OS-backed lock on shared project storage.

Processing jobs run synchronously by default. To run with Celery and Redis, install `src/requirements.txt`, start a Redis service, and set the same project storage and environment for the API and worker. From `src`, set `PROCESSING_ASYNC=True` and `DOCNEXUS_REDIS_URL=redis://localhost:6379/0` in the process environment, then run:

```powershell
python -m celery -A services.document_processing.Worker:app worker --pool=solo --loglevel=INFO
```

## Unified tables

Parsed records expose `metadata.extracted_tables` with table dimensions and zero-based cell positions, values, row and column spans, and optional Excel formula, coordinate and PDF bounding box. Record-level source, page, worksheet or slide metadata identifies the original location. Existing parser-specific row metadata is also retained. Digital PDF tables use PyMuPDF's ruled-table detector. Image-only table reconstruction and cross-page table merging are outside this implementation.

Evaluate cell extraction against labeled documents with `python -m services.document_processing.evaluate_tables manifest.json` from `src`. Each manifest entry specifies a file and its tables, with the zero-based parser record index and an expected table schema.

```json
[
  {
    "file": "invoice.csv",
    "tables": [
      {
        "record": 0,
        "table": {
          "table_index": 0,
          "row_count": 1,
          "column_count": 1,
          "cells": [{"row": 0, "column": 0, "value": "Invoice"}]
        }
      }
    ]
  }
]
```

The evaluator reports exact cell precision, recall and F1 including cell location and spans. The labeled OCR preprocessing benchmark can be repeated from the project root with `python notebooks/benchmark_phase2.py` using cached Paddle models. See the generated [benchmark measurements](notebooks/phase2_preprocessing_metrics.csv). Real business documents with verified transcriptions are still needed to establish production accuracy.
