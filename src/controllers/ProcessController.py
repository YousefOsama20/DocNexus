import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import ProcessingEnum, ProcessingEnumGroup
from models.enums.DocumentKind import DocumentKind
from models.schemas.PreprocessedDocument import PreprocessedDocument
from services.document_processing import Postgres
from services.document_processing.ParserFactory import get_parser
from services.document_processing.parsers.EmailAttachmentProcessor import (
    load_email_with_attachments,
)
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline

from .BaseController import BaseController
from .DataController import DataController
from .ProjectController import ProjectController

logger = logging.getLogger(f"docnexus.{__name__}")


class ProcessController(BaseController):

    """Load uploaded documents and split their content within a project.

    Attributes:
        project_id: Identifier of the selected project.
        project_path: Storage directory for the selected project.
    """
    def __init__(self, project_id: str):
        """Initialize processing for a project, creating its directory if needed.

        Args:
            project_id: Project storage name.

        Raises:
            ValueError: If the project name is invalid.
            OSError: If the directory cannot be created.
            ValidationError: If application settings are invalid.
        """
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)

    def get_file_extension(self, file_id: str):
        """Extract the final extension without changing its case.

        Args:
            file_id: File identifier or name to inspect.

        Returns:
            The extension including its leading period, or an empty string.
        """
        return os.path.splitext(file_id)[-1]

    def get_file_loader(self, file_id: str):
        """Locate a parser for a bare file identifier within the project.

        Args:
            file_id: Filename without separators or colons.

        Returns:
            Parser bound to the selected path, or None for an invalid identifier or
            unsupported suffix.

        Notes:
            Search the format group, the original extension directory and then the
            project root. A supported suffix can yield a parser for a missing file.
        """
        if not file_id or file_id in {'.', '..'} or any(c in file_id for c in '/\\:'):
            return None

        extension = self.get_file_extension(file_id=file_id)
        file_ext = extension.lower()
        folder = ProcessingEnumGroup.folder_for_extension(file_ext)
        file_path = os.path.join(self.project_path, folder, file_id)
        if not os.path.isfile(file_path):
            file_path = os.path.join(self.project_path, extension, file_id)
        if not os.path.isfile(file_path):
            file_path = os.path.join(self.project_path, file_id)

        return get_parser(file_path)

    def get_file_content(self, file_id: str):

        """Load records and recursively process supported email attachments.

        Args:
            file_id: Stored filename within the current project.

        Returns:
            Loader records including parsed attachments.

        Raises:
            FileNotFoundError: If the upload or its parser is missing.
            OSError: If the selected file cannot be opened.
            ValueError: If the selected parser rejects the input.

        Notes:
            Format-specific parser errors propagate to the caller.
        """
        loader = self.get_file_loader(file_id=file_id)
        if loader is None:
            raise FileNotFoundError(file_id)
        url = self.app_settings.DOCNEXUS_DATABASE_URL
        if not url:
            if not Path(loader.file_path).is_file():
                raise FileNotFoundError(file_id)
            return self._load_records(loader)

        content = Postgres.read_upload(url, self.project_id, file_id)
        with TemporaryDirectory(prefix="docnexus-parse-") as directory:
            path = Path(directory) / file_id
            path.write_bytes(content)
            records = self._load_records(get_parser(str(path)))
            for record in records:
                for key in ("source", "document_id", "parent_document_id"):
                    value = record.metadata.get(key)
                    if isinstance(value, str) and value.startswith(str(path)):
                        record.metadata[key] = file_id + value[len(str(path)):]
            return records

    def _load_records(self, loader):
        """Load native records and resolve nested attachments for email files.

        Args:
            loader: Parser bound to the source path.

        Returns:
            Source records in loader order, including supported email attachments.
        """
        extension = self.get_file_extension(loader.file_path).lower()
        if extension in {ProcessingEnum.EML.value, ProcessingEnum.MSG.value}:
            return load_email_with_attachments(loader.file_path, DataController().validate_file)
        return loader.load()

    def preprocess_file(self, file_id: str) -> PreprocessedDocument:
        """Load and annotate a file before chunking.

        Args:
            file_id: Stored filename within the selected project.

        Returns:
            Preprocessed document with one page per loader record.

        Raises:
            FileNotFoundError: If the upload or its parser is missing.
            OSError: If the selected file cannot be opened.
            ValueError: If a parser rejects the input.
            TimeoutError: If a pattern exceeds its search limit.
        """
        return NLPPreprocessingPipeline(self.app_settings).process(self.get_file_content(file_id), file_id)

    def process_file(self, file_id: str, chunk_size: int = 100, overlap_size: int = 20,
                     document_type: DocumentKind = DocumentKind.DOCUMENT):
        """Load an upload, split its records and log the outcome.

        Args:
            file_id: Stored filename within the project.
            chunk_size: Target chunk length in characters.
            overlap_size: Target overlap in characters.
            document_type: Caller-selected type for the resulting chunks.

        Returns:
            Document chunks or an empty list when no records are produced.

        Raises:
            ValueError: If a parser or the splitter rejects its input.
            FileNotFoundError: If the source or parser is missing.
            OSError: If the source cannot be opened.
            TimeoutError: If an enabled pattern exceeds its search limit.

        Notes:
            Log and propagate processing failures.
        """
        logger.info("Processing started project_id=%r file_id=%r", self.project_id, file_id)
        try:
            documents = self.get_file_content(file_id=file_id)
            chunks = self.process_file_content(
                file_content=documents,
                file_id=file_id,
                chunk_size=chunk_size,
                overlap_size=overlap_size,
                document_type=document_type,
            )
        except Exception as error:
            logger.error(
                "Processing failed project_id=%r file_id=%r error_type=%s",
                self.project_id, file_id, type(error).__name__,
            )
            raise

        if chunks:
            logger.info(
                "Processing completed project_id=%r file_id=%r documents=%d chunks=%d",
                self.project_id, file_id, len(documents), len(chunks),
            )
        else:
            logger.warning(
                "Processing produced no chunks project_id=%r file_id=%r",
                self.project_id, file_id,
            )
        return chunks

    def process_file_content(self, file_content: list, file_id: str,
                            chunk_size: int = 100, overlap_size: int = 20, preprocessed=None,
                            document_type: DocumentKind = DocumentKind.DOCUMENT):

        """Split records into chunks and retain formatted metadata-only records.

        Args:
            file_content: Loaded documents in source order.
            file_id: Source identifier for preprocessing.
            chunk_size: Target length in characters.
            overlap_size: Character overlap smaller than the chunk size for API
                requests.
            document_type: Caller-selected type for all resulting chunks.
            preprocessed: Optional existing preprocessing result to reuse when NLP is
                enabled.

        Returns:
            Flat list of document chunks and retained metadata-only records.

        Raises:
            ValueError: If the splitter rejects the chunk configuration.
            TimeoutError: If an enabled pattern exceeds its search limit.

        Notes:
            Use normalized text when preprocessing is enabled and the original records
            otherwise.
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len,
        )

        if self.app_settings.NLP_PREPROCESSING_ENABLED:
            result = preprocessed or NLPPreprocessingPipeline(self.app_settings).process(file_content, file_id)
            file_content = [
                Document(page_content=page.normalized_text, metadata=page.metadata)
                for page in result.pages
            ]
        chunks = []
        for document in file_content:
            parts = text_splitter.split_documents([document])
            if not parts and "format" in document.metadata:
                parts = [document]
            for part in parts:
                part.metadata["document_type"] = document_type.value
            chunks.extend(parts)
        return chunks


    

