import logging
import os

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import ProcessingEnum, ProcessingEnumGroup
from services.document_processing.ParserFactory import get_parser
from services.document_processing.parsers.EmailAttachmentProcessor import load_email_with_attachments

from .BaseController import BaseController
from .DataController import DataController
from .ProjectController import ProjectController


logger = logging.getLogger(f"docnexus.{__name__}")


class ProcessController(BaseController):

    def __init__(self, project_id: str):
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)

    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1]

    def get_file_loader(self, file_id: str):
        if not file_id or os.path.basename(file_id) != file_id:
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

    def process_file(self, file_id: str, chunk_size: int = 100, overlap_size: int = 20):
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
                            chunk_size: int=100, overlap_size: int=20):

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
            length_function=len,
        )

        chunks = []
        for document in file_content:
            parts = text_splitter.split_documents([document])
            if not parts and "format" in document.metadata:
                parts = [document]
            chunks.extend(parts)
        return chunks


    

