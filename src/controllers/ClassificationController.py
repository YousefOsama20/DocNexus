from models.schemas.Classification import ClassificationResult
from models.schemas.PreprocessedDocument import PreprocessedDocument
from services.classification.ClassifierFactory import default_service

from .NLPController import NLPController


class ClassificationController(NLPController):
    """Classify complete preprocessing results before text splitting."""

    def classify_text(self, text: str, document_id: str) -> ClassificationResult:
        """Preprocess inline text and classify the complete record.

        Args:
            text: Raw text in logical reading order.
            document_id: Identifier to carry into the result.

        Returns:
            Classification decision, evidence and extraction route.
        """
        return self.classify_document(self.preprocess_text(text, document_id))

    def classify_file(self, project_id: str, file_id: str) -> ClassificationResult:
        """Classify an upload after native parsing and any configured OCR.

        Args:
            project_id: Project storage name.
            file_id: Identifier returned by the upload endpoint.

        Returns:
            Decision for the entire file, including any review requirement.

        Raises:
            FileNotFoundError: If the loader is unavailable or the file is missing.
            ValueError: If the project name is invalid or a parser rejects the input.

        Notes:
            The call may create a project directory and run configured OCR.
        """
        return self.classify_document(self.preprocess_file(project_id, file_id))

    def classify_document(self, document: PreprocessedDocument) -> ClassificationResult:
        """Classify a preprocessed document with the cached service.

        Args:
            document: Ordered records with source metadata.

        Returns:
            Document type, supporting evidence and routing decision.
        """
        return default_service().classify_phase2(document)
