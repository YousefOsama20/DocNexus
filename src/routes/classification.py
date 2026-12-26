from fastapi import APIRouter

from controllers.ClassificationController import ClassificationController
from models.schemas.Classification import ClassificationResult
from models.schemas.PreprocessedDocument import PreprocessedDocument

from .nlp import processing_errors
from .schemes.classification import ClassificationFileRequest, ClassificationTextRequest
from .schemes.nlp import StorageName

classification_router = APIRouter(
    prefix="/api/v1/classification", tags=["classification"]
)


@classification_router.post("/text")
def classify_text(request: ClassificationTextRequest) -> ClassificationResult:
    """Preprocess and classify inline text.

    Args:
        request: Text and optional document identifier.

    Returns:
        Classification decision with evidence and routing information.

    Raises:
        HTTPException: If preprocessing or classification fails.
    """
    with processing_errors():
        return ClassificationController().classify_text(
            request.text, request.document_id
        )


@classification_router.post(
    "/file/{project_id}", responses={404: {"description": "Upload not found"}}
)
def classify_file(
    project_id: StorageName, request: ClassificationFileRequest
) -> ClassificationResult:
    """Classify a stored upload using native parsing and configured OCR.

    Args:
        project_id: Validated project name.
        request: Stored file identifier.

    Returns:
        Classification decision for the complete upload.

    Raises:
        HTTPException: If the upload is missing (404) or processing fails (500).
    """
    with processing_errors():
        return ClassificationController().classify_file(project_id, request.file_id)


@classification_router.post("/document")
def classify_document(document: PreprocessedDocument) -> ClassificationResult:
    """Classify existing evidence without running OCR again.

    Args:
        document: Preprocessed document, such as the document from a completed job.

    Returns:
        Classification decision and extraction route.

    Raises:
        HTTPException: If classification fails.
    """
    with processing_errors():
        return ClassificationController().classify_document(document)
