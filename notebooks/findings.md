# Observations from the processing tests

## Upload policy

Notebook 01 demonstrates that a corrupt payload named invoice.exe with an application/pdf header passes validation. An empty text upload passes, too. DataController documents metadata-only validation. Treat the result as a MIME and size policy decision. It offers no assurance that a decoder can read the bytes. Notebook 04 shows a corrupt PDF raising FileDataError when parsed.

## Format support

ProcessingEnumGroup groups .doc with Word documents, while ParserFactory only registers .docx. The folder classification alone cannot establish which inputs can be parsed. No legacy Word parser was exercised.

## OCR reading order

The rotated synthetic invoice is a regression candidate. On a 90-degree rotation the direct Paddle adapter and reading_text returned the total before the quantity and invoice number. The same text in the upright fixture was in the expected order. This benchmark uses the adapter directly, without page orientation correction. It does not establish a defect in orientation-enabled processing. Compare sample rows in ocr_metrics.csv before relying on confidence thresholds.

## Evidence limits

The OCR adapter contracts include simulated TSV, cache, timeout and fallback behavior. Tesseract live accuracy remains unknown in this environment. The abstract BaseOCRProvider.recognize declaration has no implementation to execute. The factory tests check inheritance and the abstract construction guard. All labeled images are synthetic, and the small corpus cannot establish production accuracy.

## Arabic and mixed-script recognition

The shaped Arabic fixture reads فاتورة ١٢٣. Paddle returned فاتورة ١٣, omitting the middle digit. With the mixed fixture Invoice 123 فاتورة, the Arabic recognizer returned noie فاتورة. The live tests record transcription quality separately from the structural checks. In these two samples, relying on the recognition result alone would lose important invoice information.
