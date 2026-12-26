import logging
from collections.abc import Sequence
from copy import deepcopy
from functools import lru_cache

from langchain_core.documents import Document

from helpers.NLPSettings import NLPSettings
from helpers.config import get_settings
from models.schemas.PreprocessedDocument import Block, Language, Page, PreprocessedDocument, Span
from .ArabicTextProcessor import ArabicTextProcessor
from .DigitNormalizer import DigitNormalizer
from .EvidenceMapper import EvidenceMapper
from .HeaderFooterDetector import HeaderFooterDetector
from .LanguageDetector import LanguageDetector
from .LineReconstructor import LineReconstructor
from .PatternDetector import PatternDetector
from .SourceBlocks import source_blocks
from .TextSegmenter import TextSegmenter
from .UnicodeNormalizer import UnicodeNormalizer
from .WhitespaceNormalizer import WhitespaceNormalizer

logger = logging.getLogger(f"docnexus.{__name__}")


class NLPPreprocessingPipeline:
    """Normalize and annotate native, hybrid and OCR records.

    Attributes:
        config: Active preprocessing settings.
        detector: Language and script detector.
        patterns: Compiled candidate matchers.
        unicode: Configured grapheme normalizer.
    """

    def __init__(self, settings: NLPSettings | None = None) -> None:
        """Prepare reusable preprocessing components.

        Args:
            settings: NLP settings or None to load application settings.

        Raises:
            ValidationError: If application settings fail validation.
            regex.error: If an enabled custom pattern is invalid.
        """
        self.config = settings or get_settings()
        self.detector = LanguageDetector(self.config.NLP_LANGUAGE_MIN_CONFIDENCE)
        self.patterns = PatternDetector(self.config.NLP_CUSTOM_PATTERNS if
                                        self.config.NLP_PATTERN_DETECTION_ENABLED and
                                        self.config.NLP_PREPROCESSING_ENABLED else None)
        self.unicode = UnicodeNormalizer(self.config.NLP_UNICODE_NORMALIZATION_FORM)

    def language(self, text: str) -> Language:
        """Detect language only when both preprocessing switches permit it.

        Args:
            text: Text to analyze.

        Returns:
            Language evidence or an undetermined result when disabled.
        """
        if self.config.NLP_PREPROCESSING_ENABLED and self.config.NLP_LANGUAGE_DETECTION_ENABLED:
            return self.detector.detect(text)
        return Language()

    def process(self, documents: Sequence[Document], document_id: str) -> PreprocessedDocument:
        """Process loader records in order and preserve original evidence.

        Args:
            documents: Documents containing text and source metadata.
            document_id: Identifier for the complete source.

        Returns:
            Document with annotated pages and a language result for the combined
            normalized text.

        Raises:
            TimeoutError: If a pattern exceeds its search limit.
            KeyError: If required source block or cell metadata is missing.

        Notes:
            Build source blocks from copied metadata before classifying repeated
            margins. Log exception types and propagate failures. Disabled preprocessing
            still returns raw text, source blocks and identity mappings.

        Examples:
            records = [Document(page_content="Invoice number: 42")]
            result = NLPPreprocessingPipeline(NLPSettings()).process(records, "example")
            page = result.pages[0]
        """
        try:
            records = [(doc.metadata.get("page_number", 1),
                        source_blocks(doc.page_content, deepcopy(doc.metadata), str(i)))
                       for i, doc in enumerate(documents)]
            if self.config.NLP_PREPROCESSING_ENABLED and self.config.NLP_HEADER_FOOTER_DETECTION_ENABLED:
                HeaderFooterDetector.apply(records)
            pages = [self._page(doc, i, *records[i]) for i, doc in enumerate(documents)]
            return PreprocessedDocument(document_id=document_id, pages=pages,
                                        language=self.language("\n".join(p.normalized_text for p in pages)))
        except Exception as error:
            logger.error("NLP preprocessing failed error_type=%s", type(error).__name__)
            raise

    def _page(self, doc: Document, index: int, number: int, blocks: list[Block]) -> Page:
        """Normalize a record and annotate its final text.

        Args:
            doc: Loader document with raw text and metadata.
            index: Zero-based record index for span IDs.
            number: Source page number.
            blocks: Aligned blocks to annotate with language.

        Returns:
            Page with raw text, mappings, operations and enabled annotations.

        Raises:
            TimeoutError: If candidate matching exceeds its time limit.

        Notes:
            Apply Unicode, whitespace, Arabic and digit transformations before
            reconstructing prose lines. Skip line reconstruction for structured records.
            Preserve source evidence even when preprocessing is disabled.
        """
        c = self.config
        raw = doc.page_content
        src = EvidenceMapper(raw)
        meta = doc.metadata
        table = meta.get("type") in ("table", "heading", "cell") or meta.get("format") in (
            "csv", "xlsx", "xls", "json", "xml")
        if c.NLP_PREPROCESSING_ENABLED:
            if c.NLP_UNICODE_NORMALIZATION_ENABLED:
                self.unicode.apply(src)
            detect = lru_cache(maxsize=256)(self.language)
            for block in blocks:
                block.language = detect(block.raw_text)
            detect.cache_clear()
            if c.NLP_WHITESPACE_NORMALIZATION_ENABLED:
                WhitespaceNormalizer.apply(src, table, c.NLP_PRESERVE_PARAGRAPHS,
                                           c.NLP_PRESERVE_TABLE_STRUCTURE)
            if c.NLP_ARABIC_PROCESSING_ENABLED:
                ArabicTextProcessor.apply(src, c.NLP_ARABIC_REMOVE_DIACRITICS,
                                          c.NLP_ARABIC_REMOVE_TATWEEL)
            if c.NLP_DIGIT_NORMALIZATION_ENABLED:
                DigitNormalizer.apply(src)
            if c.NLP_LINE_RECONSTRUCTION_ENABLED and not table:
                LineReconstructor.apply(src, blocks)
        page = Page(page_number=number, raw_text=raw, metadata=deepcopy(meta), blocks=blocks,
                    normalized_text=src.text, language=self.language(src.text),
                    operations=src.operations, mappings=src.mappings(),
                    bidi_controls=ArabicTextProcessor.controls(raw))
        if not c.NLP_PREPROCESSING_ENABLED:
            return page

        def span(a: int, b: int, kind: str) -> Span:
            """Attach source references to a normalized span.

            Args:
                a: Inclusive start offset.
                b: Exclusive end offset.
                kind: Annotation category.

            Returns:
                Span with a record-specific identifier and contributing block IDs.

            Raises:
                ValueError: If the normalized interval is invalid.
            """
            return Span(id=f"{index}-{kind}-{a}", type=kind, value=src.text[a:b],
                        start=a, end=b, block_ids=src.references(blocks, a, b))

        if c.NLP_SENTENCE_SEGMENTATION_ENABLED:
            for a, b in TextSegmenter.paragraphs(src.text):
                paragraph = span(a, b, "paragraph")
                page.paragraphs.append(paragraph)
                for left, right in TextSegmenter.sentences(src.text, a, b):
                    sentence = span(left, right, "sentence")
                    sentence.paragraph_id = paragraph.id
                    page.sentences.append(sentence)
        if c.NLP_PATTERN_DETECTION_ENABLED:
            page.patterns = [span(*match) for match in self.patterns.detect(src.text)]
        return page
