from pathlib import Path

from langchain_core.documents import Document

from helpers.NLPSettings import PublicNLPSettings
from models.schemas.PreprocessedDocument import PreprocessedDocument
from services.nlp_preprocessing.NLPPreprocessingPipeline import NLPPreprocessingPipeline
from .BaseController import BaseController
from .ProcessController import ProcessController


class NLPController(BaseController):
    """Provide structured preprocessing without chunking the result."""

    def preprocess_file(self, project_id: str, file_id: str) -> PreprocessedDocument:
        """Use the existing upload resolver and native or OCR loader."""
        controller = ProcessController(project_id)
        loader = controller.get_file_loader(file_id)
        if loader is None or not Path(loader.file_path).is_file():
            raise FileNotFoundError
        return controller.preprocess_file(file_id)

    def preprocess_text(self, text: str, document_id: str) -> PreprocessedDocument:
        """Process one in-memory record without creating project files."""
        pipeline = NLPPreprocessingPipeline(self.app_settings)
        return pipeline.process([Document(page_content=text)], document_id)

    def public_config(self) -> PublicNLPSettings:
        """Copy only the explicitly public fields."""
        return PublicNLPSettings(**self.app_settings.model_dump(include=set(PublicNLPSettings.model_fields)))
