import logging
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException

from controllers import NLPController
from helpers.NLPSettings import PublicNLPSettings
from models import ResponseSignal
from models.schemas.PreprocessedDocument import PreprocessedDocument
from .schemes.nlp import NLPFileRequest, NLPTextRequest, StorageName

logger = logging.getLogger(f"docnexus.{__name__}")
nlp_router = APIRouter(prefix="/api/v1/nlp", tags=["nlp"])


@contextmanager
def processing_errors() -> Iterator[None]:
    """Keep parser errors and document contents out of HTTP errors and logs."""
    try:
        yield
    except FileNotFoundError:
        raise HTTPException(404, "Upload not found") from None
    except Exception as error:
        logger.error("Preprocessing failed error_type=%s", type(error).__name__)
        raise HTTPException(500, ResponseSignal.PROCESSING_FAILED.value) from None


@nlp_router.post("/preprocess/{project_id}", responses={404: {"description": "Upload not found"}})
def preprocess_file(project_id: StorageName, request: NLPFileRequest) -> PreprocessedDocument:
    """Return the uploaded document with page annotations and evidence."""
    with processing_errors():
        return NLPController().preprocess_file(project_id, request.file_id)


@nlp_router.post("/preprocess-text")
def preprocess_text(request: NLPTextRequest) -> PreprocessedDocument:
    """Normalize and annotate text in memory."""
    with processing_errors():
        return NLPController().preprocess_text(request.text, request.document_id)


@nlp_router.get("/config")
def public_config() -> PublicNLPSettings:
    """Return active public NLP settings."""
    return NLPController().public_config()
