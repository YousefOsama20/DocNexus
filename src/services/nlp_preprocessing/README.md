# Phase 2D preprocessing

Install `src/requirements.txt` and run the following from `src`. The [complete structured example](example.json) was generated with this input.

```python
from langchain_core.documents import Document
from helpers.NLPSettings import NLPSettings
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline

raw = "Payment  Status: Not Paid\n\nINV-٢٠٢٦-۰۰۱"
pipeline = NLPPreprocessingPipeline(NLPSettings())
result = pipeline.process([Document(page_content=raw)], "sample")
page = result.pages[0]
invoice = page.patterns[0]
assert invoice.value == "INV-2026-001"
assert page.normalized_text[invoice.start:invoice.end] == invoice.value
print(page.trace(invoice.start, invoice.end))
print(result.model_dump_json(indent=2))
```

## HTTP API

Start `python main.py` from `src` and open [Swagger UI](http://localhost:5050/docs). Both POST routes return the [structured document](example.json) before chunking.

| Method | Path | JSON body |
| --- | --- | --- |
| POST | `/api/v1/nlp/preprocess/{project_id}` | `{"file_id":"<file_id returned by upload>"}` |
| POST | `/api/v1/nlp/preprocess-text` | `{"text":"Payment  Status: Not Paid\n\nINV-٢٠٢٦-۰۰۱","document_id":"sample"}` |
| GET | `/api/v1/nlp/config` | None |

Upload first through `POST /api/v1/data/upload/{project_id}` with multipart field `file`. Use the same project ID for preprocessing. Inline requests skip storage and default to document ID `inline`. Config returns switches, normalization form and confidence threshold, excluding custom expressions. Missing uploads return 404, invalid request fields return 422, and processing failures return 500.

Responses include original document content and loader metadata. The application has no project authorization on these routes. Restrict access before exposing them outside a trusted environment.

## Integration and evidence

`ProcessController.preprocess_file(file_id)` loads a stored file and returns a Pydantic `PreprocessedDocument`. The existing process endpoint splits normalized records and retains loader metadata. Use the controller method for full evidence. The HTTP chunk response omits the additional raw document and annotations.

Pass one LangChain document for a block or page, or a sequence for a file. For direct OCR input, use `Document(page_content=ocr.raw_text, metadata=ocr.metadata())`. Supply `page_number` in metadata for multipage detection. Each loader record stays separate, including spreadsheet rows and Word paragraphs. Unnumbered records default to page 1. Reading order follows the loader.

1. SourceBlocks aligns native PDF and OCR metadata to raw text. Missing regions receive line references. Ambiguous matches retain a conservative range and the original metadata, including available geometry, confidence and layout.
2. HeaderFooterDetector compares first and last blocks across numbered records before joining lines. It assigns roles without deleting content.
3. EvidenceMapper tracks Unicode, spacing, Arabic presentation forms, digits and line joins. LineReconstructor checks geometry for cross-block joins. It uses conservative prose rules where only plain lines are available.
4. TextSegmenter and PatternDetector emit normalized spans with block IDs. Resolve IDs against the enclosing page. Candidates may overlap and require verification.

Offsets are zero-based Python character indices with exclusive ends, local to each record. Block offsets and bidi control positions refer to raw text. Sentence, paragraph and candidate offsets refer to normalized text. The mappings include zero-width entries for deletions. An ambiguous mapping points to the supporting interval as a whole. Check both mapping and block ambiguity before using coordinates. Geometry describes source blocks only.

## Configuration

Application callers use `Settings` from `helpers.config`. Standalone callers can pass `NLPSettings`. See [the environment template](../../.env.example) for switches and defaults. NFC preserves compatibility characters. NFKC and NFKD can alter business symbols. Arabic presentation forms expand separately by default. Diacritic and Tatweel removal are opt-in. Raw preservation and evidence mapping must stay enabled. The master switch bypasses transformations. Custom patterns are a JSON object such as `{"branch":"BR-[0-9]+"}`. Use trusted expressions. Matching has a two-second timeout per rule and failures propagate.

## CPU choices and limits

LanguageDetector uses cached, seeded langdetect profiles for longer script samples and domain vocabulary for short labels. Scores are heuristic. A code of `und` means insufficient evidence and `mul` means multiple languages passed the threshold. Names, OCR noise and languages sharing a script can be misclassified. The script list is finite. Lingua's bundled models required a larger download that stalled during setup. fastText would require distributing a separate model. This comparison concerns deployment, not measured accuracy.

Punctuation rules avoid loading spaCy pipelines. They handle common titles and internal punctuation but unusual abbreviations can split incorrectly. Unicode operations suffice for the requested Arabic processing without CAMeL Tools or display reshaping. Line joins, compound hyphens and repeated margins are heuristic. Review ambiguous layouts and unusual tables against raw text. Very large records require memory proportional to their character count.

For word-level OCR, repeated words receive separate offsets when every token matches the provider sequence in order. Otherwise the mapper falls back to conservative text matching. Margin detection uses the provider's block, paragraph and line numbers to classify whole lines. Different provider paragraphs prevent cross-line joins.

For unlabelled tables, tabs between values and repeated column positions on adjacent rows are layout cues. Set `metadata={"type": "table"}` for known tables to preserve irregular spacing. Candidate values include their labels when matched, for example `Invoice No. A-12`.

Run `python -m pytest -q` from the repository root.
