import logging
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from controllers import NLPController
from helpers.NLPSettings import PublicNLPSettings
from models import ResponseSignal
from models.schemas.PreprocessedDocument import PreprocessedDocument

from .schemes.nlp import NLPFileRequest, NLPTextRequest, StorageName

logger = logging.getLogger(f"docnexus.{__name__}")
nlp_router = APIRouter(prefix="/api/v1/nlp", tags=["nlp"])


@contextmanager
def processing_errors() -> Iterator[None]:
    """Translate processing failures into HTTP errors without logging document contents.

    Yields:
        Control to the protected operation.

    Raises:
        HTTPException: For missing files or processing failures.

    Notes:
        Log only the exception type for internal failures.
    """
    try:
        yield
    except (HTTPException, SQLAlchemyError):
        raise
    except FileNotFoundError:
        raise HTTPException(404, "Upload not found") from None
    except Exception as error:
        logger.error("Preprocessing failed error_type=%s", type(error).__name__)
        raise HTTPException(500, ResponseSignal.PROCESSING_FAILED.value) from None


@nlp_router.post("/preprocess/{project_id}", responses={404: {"description": "Upload not found"}})
def preprocess_file(project_id: StorageName, request: NLPFileRequest) -> PreprocessedDocument:
    """Return structured evidence for a stored upload.

    Args:
        project_id: Validated project name.
        request: Stored file identifier and chosen document type.

    Returns:
        Document with page annotations and source mappings.

    Raises:
        HTTPException: If the upload is missing (404) or processing fails (500).
    """
    with processing_errors():
        document = NLPController().preprocess_file(project_id, request.file_id)
        document.document_type = request.document_type
        return document


@nlp_router.post("/preprocess-text")
def preprocess_text(request: NLPTextRequest) -> PreprocessedDocument:
    """Normalize and annotate inline text.

    Args:
        request: Text and optional evidence identifier.

    Returns:
        Single-record document with normalization and evidence data.

    Raises:
        HTTPException: If preprocessing fails.
    """
    with processing_errors():
        return NLPController().preprocess_text(request.text, request.document_id)


@nlp_router.get("/config")
def public_config() -> PublicNLPSettings:
    """Report active public NLP settings.

    Returns:
        Preprocessing switches and thresholds without custom patterns.
    """
    return NLPController().public_config()
