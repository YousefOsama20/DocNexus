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
        """Load and annotate a project upload, creating the project directory if needed.

        Args:
            project_id: Project directory name.
            file_id: Bare stored filename.

        Returns:
            Structured document with source mappings and page annotations.

        Raises:
            FileNotFoundError: If the loader is unavailable or the file is missing.
            ValueError: If the project identifier is invalid or a parser rejects the
                file.
        """
        controller = ProcessController(project_id)
        loader = controller.get_file_loader(file_id)
        if loader is None or not Path(loader.file_path).is_file():
            raise FileNotFoundError
        return controller.preprocess_file(file_id)

    def preprocess_text(self, text: str, document_id: str) -> PreprocessedDocument:
        """Annotate a single in-memory record without writing project files.

        Args:
            text: Original text to normalize.
            document_id: Identifier for the resulting evidence.

        Returns:
            Preprocessed document containing one page.
        """
        pipeline = NLPPreprocessingPipeline(self.app_settings)
        return pipeline.process([Document(page_content=text)], document_id)

    def public_config(self) -> PublicNLPSettings:
        """Select the public preprocessing settings.

        Returns:
            Switches and thresholds exposed by PublicNLPSettings, excluding custom
            patterns.
        """
        return PublicNLPSettings(**self.app_settings.model_dump(include=set(PublicNLPSettings.model_fields)))
