import logging
import os

from langchain_core.documents import Document
from models.schemas.PreprocessedDocument import PreprocessedDocument
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import ProcessingEnum, ProcessingEnumGroup
from services.document_processing.ParserFactory import get_parser
from services.document_processing.parsers.EmailAttachmentProcessor import load_email_with_attachments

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
        """Load application settings and resolve the project directory.

        Args:
            project_id: Identifier used to select the upload directory.

        Raises:
            OSError: If the project directory cannot be created.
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
        """Select a parser for a bare file identifier within the project.

        Search the format group directory, the original extension directory, and then
        the project root.

        Args:
            file_id: Identifier expected to match its own basename.

        Returns:
            A parser bound to the selected path, or None for a rejected identifier or
            unsupported suffix.

        Notes:
            For a supported suffix, the returned parser can still point to a missing
            file.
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

        """Load documents and process nested email attachments when applicable.

        Args:
            file_id: Stored file identifier within the project.

        Returns:
            A list of documents, including email attachment records when applicable. An
            unrecognized file identifier yields an empty list.

        Raises:
            OSError: If a selected file cannot be opened.
        """
        loader = self.get_file_loader(file_id=file_id)
        if loader is None:
            return []
        extension = self.get_file_extension(file_id).lower()
        logger.debug("Loading document file_id=%r extension=%r", file_id, extension)
        if extension in {
            ProcessingEnum.EML.value,
            ProcessingEnum.MSG.value,
        }:
            return load_email_with_attachments(loader.file_path, DataController().validate_file)
        return loader.load()

    def preprocess_file(self, file_id: str) -> PreprocessedDocument:
        """Return structured evidence before chunking."""
        return NLPPreprocessingPipeline(self.app_settings).process(self.get_file_content(file_id), file_id)

    def process_file(self, file_id: str, chunk_size: int = 100, overlap_size: int = 20):
        """Load and split an uploaded file while logging processing outcomes.

        Args:
            file_id: Stored file identifier within the project.
            chunk_size: Target chunk length in characters.
            overlap_size: Target number of overlapping characters in adjacent chunks.

        Returns:
            The resulting document chunks, or an empty list when no records are
            produced.

        Raises:
            ValueError: If the text splitter rejects the chunk configuration.
            OSError: If the underlying document cannot be opened.

        Notes:
            Parsing and splitting errors are logged and propagated.
        """
        logger.info("Processing started project_id=%r file_id=%r", self.project_id, file_id)
        try:
            documents = self.get_file_content(file_id=file_id)
            chunks = self.process_file_content(
                file_content=documents,
                file_id=file_id,
                chunk_size=chunk_size,
                overlap_size=overlap_size,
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
                            chunk_size: int=100, overlap_size: int=20, preprocessed=None):

        """Split document text and preserve metadata-only records with a format.

        Args:
            file_content: Loaded documents to split in their existing order.
            file_id: Source identifier for preprocessing.
            chunk_size: Target chunk length in characters.
            overlap_size: Target number of overlapping characters in adjacent chunks.

        Returns:
            A flat list of chunks and any retained metadata-only documents.

        Raises:
            ValueError: If the text splitter rejects the chunk configuration.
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
            chunks.extend(parts)
        return chunks


    

