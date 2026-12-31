from typing import Any, Literal

from pydantic import BaseModel

from models.enums.DocumentKind import DocumentKind

from .PreprocessedDocument import PreprocessedDocument


class ProcessingResult(BaseModel):
    """Represent the completed preprocessing and chunking result.

    Attributes:
        document: Structured preprocessed document.
        chunks: JSON-compatible document chunk dictionaries.
    """
    document: PreprocessedDocument
    chunks: list[dict[str, Any]]


class ProcessingJob(BaseModel):
    """Represent the persisted lifecycle state of a processing job.

    Attributes:
        job_id: Deterministic job identifier.
        file_id: Source upload identifier.
        document_type: Type selected when submitting the job.
        status: Current execution state.
        checkpoint: Last persisted processing stage.
        attempts: Number of execution claims.
        error: Optional failure signal.
        result: Completed processing result, when available.
    """
    job_id: str
    file_id: str
    document_type: DocumentKind = DocumentKind.DOCUMENT
    status: Literal["queued", "running", "completed", "failed"]
    checkpoint: Literal["pending", "parsed", "preprocessed", "completed"]
    attempts: int
    error: str | None = None
    result: ProcessingResult | None = None
