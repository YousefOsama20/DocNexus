# DocNexus processing notebooks

Use a fresh Python 3.10+ kernel with the project dependencies. The workspace selects the Agent Conda environment. From the repository root in PowerShell run

```powershell
conda activate Agent
python -m pip install -r src/requirements-test.txt -r notebooks/requirements.txt
python notebooks/run.py
```

For interactive inspection open any notebook in VS Code or Jupyter, select that interpreter and run all cells from the repository root or notebooks directory. Restart the kernel after an interrupted run. The final cell restores settings and profiling hooks and removes temporary data. No personal files are needed. The small invoice in samples supplies the printed reference. Other inputs are generated in memory or in temporary directories by the notebooks and src/tests fixtures.

| Notebook | Main evidence |
| --- | --- |
| 01 | Declared upload policy, filename cleanup and collision handling |
| 02 | Parser routing, EXIF, transparency, TIFF limits, Office, email and structured formats |
| 04 | Native text, page geometry, scanned and hybrid routing, PDF duplicate removal |
| 05 | Image quality, individual filters, transform inversion and automatic preprocessing |
| 06 | OCR adapters, cache, errors, fallback, metric CLI and optional inference |
| 07 | Multilingual normalization, layout, evidence spans and character offsets |
| 08 | Embedded table structure in Word, spreadsheets, CSV, HTML and slides |
| 10 | Temporary local uploads, parsing, OCR evidence, NLP, chunking and API responses |

The numbering follows the task. No file hashing, file deduplication or object storage service exists in this checkout. PDF duplicate suppression compares OCR and native blocks. Image and OCR controller files have no callable implementations. There is no standalone scanned-table detector, table bounding region or cross-page table merger.

## Optional inference

The default run uses test doubles for inference. To enable CPU recognition with locally provisioned dependencies run

```powershell
$env:DOCNEXUS_LIVE = '1'
python notebooks/run.py
Remove-Item Env:DOCNEXUS_LIVE
```

Tesseract requires its executable on PATH and eng or ara language packs. Paddle requires the optional project dependencies and cached PP-OCRv5 mobile detection, recognition and text-line orientation weights under ~/.paddlex/official_models. Only enable live inference with complete caches. The project constructor can fetch missing model resources. No model installation is part of the default suite. Arabic fixtures use PyMuPDF HTML shaping and a known source transcription. Mixed-language Paddle input uses the Arabic recognizer because its adapter accepts a single code.

## Reading the evidence

- results.csv records each check and pytest parameter case, including repeats in different notebooks. Times are seconds and include profiling overhead. Nested stage timings overlap. Checks validate contracts. A passing inference row can still have transcription errors.
- coverage.csv lists definitions found by AST inspection, planned coverage and observed notebook numbers from Python call profiling. Counts include constructors, private methods and nested functions. A call can occur on an error path or with a simulated dependency. This measures reachability, not branch coverage or independent correctness of every line.
- The live OCR notebook exports ocr_metrics.csv when measurements are available. CER and WER use whitespace-normalized fixture text. Lower error rates indicate closer transcription. Provider confidence scales differ. Do not rank engines by confidence.
- run.py executes notebooks sequentially in separate kernels, validates notebook structure and collects reports without embedding transient paths or images in the notebooks. It exits unsuccessfully for assertion failures or kernel errors. Run all cells interactively to see figures and structured output.
- The reports describe the source tree at execution time, including local edits. Regenerate after changing production code. pytest scenarios point to the original test functions under src/tests.

Use synthetic samples for regression checks. Real receipts, Arabic scans with verified layout, unusual email encodings and complex financial tables still need representative labeled examples before making accuracy claims.

See [observations](findings.md), [check results](results.csv), [runtime coverage](coverage.csv) and [live OCR measurements](ocr_metrics.csv) for the recorded run.
