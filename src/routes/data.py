import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import aiofiles
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from controllers import DataController, ProcessController, ProjectController
from helpers.config import Settings, get_settings
from models import ResponseSignal
from models.database.connection import local_sessions
from models.database.models import LocalDocument
from models.schemas.ProcessingJob import ProcessingJob
from services.document_processing import Postgres
from services.document_processing.Jobs import JobStore
from services.document_processing.UploadValidation import (
    InvalidUpload,
    validate_payload,
)

from .schemes.data import ProcessRequest
from .schemes.nlp import StorageName

logger = logging.getLogger(f"docnexus.{__name__}")
data_router = APIRouter(prefix="/api/v1/data", tags=["api_v1", "data"])


def metadata_db(project: Path):
    """Prepare the local catalog session factory for a project directory."""
    return local_sessions(project / ".documents.sqlite3", LocalDocument)


def store_validated(project, staged, destination, file_id, filename, mime, size, digest,
                    project_id, database_url):
    """Validate and persist a staged upload with project-local deduplication.

    Args:
        project: Project storage directory.
        staged: Temporary file with its format suffix.
        destination: Final path within the project.
        file_id: Generated storage identifier.
        filename: Original client filename.
        mime: Declared MIME type.
        size: Actual byte count.
        digest: SHA-256 digest of the staged bytes.
        project_id: Project scope for the database.
        database_url: Optional PostgreSQL connection URL.

    Returns:
        Catalog record and a flag indicating reuse of an existing file.

    Raises:
        InvalidUpload: If payload validation fails.
        OSError: If file operations fail.
        SQLAlchemyError: If the catalog transaction fails.
        ValueError: If the destination lies outside the project.

    Notes:
        PostgreSQL commits metadata and bytes in a single transaction.
        SQLite uses an immediate transaction to serialize digest checks. Replace stale
        entries for missing files. Remove the moved file if committing fails.
    """
    validate_payload(staged, mime)
    if database_url:
        return Postgres.store_upload(
            database_url, project_id, staged, file_id, filename, mime, size, digest
        )
    moved = False
    try:
        with metadata_db(project).begin() as db:
            db.connection().exec_driver_sql("BEGIN IMMEDIATE")
            prior = db.scalar(select(LocalDocument).where(LocalDocument.sha256 == digest))
            if prior and (project / prior.relative_path).is_file():
                return {"file_id": prior.file_id, "sha256": digest}, True
            if prior:
                db.delete(prior)
                db.flush()
            db.add(LocalDocument(
                file_id=file_id, sha256=digest, filename=filename, content_type=mime,
                size=size, stored_at=datetime.now(timezone.utc).isoformat(),
                relative_path=str(destination.relative_to(project)),
            ))
            db.flush()
            staged.replace(destination)
            moved = True
    except BaseException:
        if moved:
            destination.unlink(missing_ok=True)
        raise
    return {"file_id": file_id, "sha256": digest}, False


@data_router.post("/upload/{project_id}")
async def upload_data(project_id: StorageName, file: UploadFile,
                      app_settings: Annotated[Settings, Depends(get_settings)]):
    """Stream and store a multipart upload in project storage.

    Args:
        project_id: Validated project name.
        file: Incoming file and declared metadata.
        app_settings: Settings supplying the stream buffer and size limit.

    Returns:
        Success signal, file ID, SHA-256 digest and duplicate flag, or a 400 JSON error
        response.

    Raises:
        OSError: If closing the upload fails.

    Notes:
        Check metadata before reading. Enforce the size limit during streaming, then
        validate and deduplicate the staged payload in a worker thread. Close the upload
        after entering the staging path. The project name scopes storage. The handler
        performs no caller authentication or project access check.
    """
    controller = DataController()
    accepted, signal = controller.validate_uploaded_file(file)
    if not accepted:
        return JSONResponse(status_code=400, content={"signal": signal})
    try:
        project = Path(ProjectController().get_project_path(project_id))
        destination, file_id = controller.generate_unique_filepath(file.filename or "", project_id)
        destination = Path(destination)
        digest = hashlib.sha256()
        size = 0
        with TemporaryDirectory(prefix=".upload-", dir=project) as directory:
            staged = Path(directory) / file_id
            async with aiofiles.open(staged, "wb") as stream:
                while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                    size += len(chunk)
                    if size > app_settings.FILE_MAX_SIZE * controller.size_scale:
                        raise InvalidUpload(ResponseSignal.FILE_SIZE_EXCEEDED.value)
                    digest.update(chunk)
                    await stream.write(chunk)
            record, duplicate = await run_in_threadpool(
                store_validated, project, staged, destination, file_id,
                file.filename or "", file.content_type, size, digest.hexdigest(),
                project_id, app_settings.DOCNEXUS_DATABASE_URL,
            )
        return {"signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
                "file_id": record["file_id"], "sha256": record["sha256"],
                "duplicate": duplicate}
    except SQLAlchemyError:
        raise
    except InvalidUpload as error:
        return JSONResponse(status_code=400, content={"signal": str(error)})
    except Exception as error:
        logger.error("Upload failed error_type=%s", type(error).__name__)
        return JSONResponse(status_code=400, content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value})
    finally:
        await file.close()


@data_router.get("/documents/{project_id}/{file_id}")
def document_metadata(project_id: StorageName, file_id: StorageName):
    """Look up a stored upload in the project catalog.

    Args:
        project_id: Validated project name.
        file_id: Stored file identifier.

    Returns:
        Catalog metadata including the digest, or a 404 JSON response.

    Raises:
        SQLAlchemyError: If the catalog query fails.
        OSError: If the project directory cannot be created.
    """
    url = get_settings().DOCNEXUS_DATABASE_URL
    if url:
        record = Postgres.metadata(url, project_id, file_id)
    else:
        project = Path(ProjectController().get_project_path(project_id))
        with metadata_db(project)() as db:
            local = db.get(LocalDocument, file_id)
            record = None if local is None else {
                column.name: getattr(local, column.name) for column in LocalDocument.__table__.columns
            }
    if record is None:
        return JSONResponse(status_code=404, content={"signal": ResponseSignal.FILE_NOT_FOUND.value})
    return dict(record)


@data_router.post("/process/{project_id}")
def process_endpoint(project_id: StorageName, process_request: ProcessRequest):
    """Parse and chunk an uploaded file synchronously.

    Args:
        project_id: Validated project name.
        process_request: Stored file ID and chunking options.

    Returns:
        Document chunks or a JSON error response with status 404 for missing files, 422
        for processing errors or 400 for empty results.

    Raises:
        OSError: If the project directory cannot be created.
    """
    controller = ProcessController(project_id)
    try:
        chunks = controller.process_file(
            file_id=process_request.file_id, chunk_size=process_request.chunk_size,
            overlap_size=process_request.overlap_size, document_type=process_request.document_type,
        )
    except FileNotFoundError:
        return JSONResponse(status_code=404, content={"signal": ResponseSignal.FILE_NOT_FOUND.value})
    except SQLAlchemyError:
        raise
    except Exception as error:
        logger.error("Processing failed error_type=%s", type(error).__name__)
        return JSONResponse(status_code=422, content={"signal": ResponseSignal.PROCESSING_FAILED.value})
    if not chunks:
        return JSONResponse(status_code=400, content={"signal": ResponseSignal.PROCESSING_FAILED.value})
    return chunks

def dispatch_job(project_id, job_id, store):
    """Dispatch a persistent job to Celery or run it synchronously.

    Args:
        project_id: Project storage identifier.
        job_id: Persistent job identifier.
        store: Project job store.

    Raises:
        HTTPException: If queue submission fails.
        FileNotFoundError: If the synchronous job is missing.
        SQLAlchemyError: If job storage fails.
    """
    if get_settings().PROCESSING_ASYNC:
        from services.document_processing.Worker import process_job
        try:
            process_job.delay(project_id, job_id)
        except Exception:
            raise HTTPException(503, "Processing queue unavailable") from None
    else:
        store.run(job_id)


@data_router.post("/jobs/{project_id}", response_model=ProcessingJob)
def create_job(project_id: StorageName, request: ProcessRequest):
    """Create or reuse a processing job and dispatch eligible work.

    Args:
        project_id: Validated project name.
        request: File identifier and processing options.

    Returns:
        Current job state, including any stored result.

    Raises:
        HTTPException: If the upload is missing or queue submission fails.
        SQLAlchemyError: If job storage fails.

    Notes:
        A completed job can be reused. A synchronous processing failure is recorded in
        the returned job state.
    """
    store = JobStore(project_id)
    try:
        job_id = store.create(request)
    except FileNotFoundError:
        raise HTTPException(404, "Upload not found") from None
    if store.get(job_id).status in {"queued", "running"}:
        dispatch_job(project_id, job_id, store)
    return store.get(job_id)


@data_router.get("/jobs/{project_id}/{job_id}", response_model=ProcessingJob)
def job_status(project_id: StorageName, job_id: str):
    """Retrieve a processing job and its available result.

    Args:
        project_id: Validated project name.
        job_id: Persistent job identifier.

    Returns:
        Current job state and latest checkpoint.

    Raises:
        HTTPException: If the job is missing.
        SQLAlchemyError: If job storage fails.
    """
    try:
        return JobStore(project_id).get(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "Job not found") from None


@data_router.post("/jobs/{project_id}/{job_id}/retry", response_model=ProcessingJob)
def retry_job(project_id: StorageName, job_id: str):
    """Requeue a failed job and dispatch queued or running work.

    Args:
        project_id: Validated project name.
        job_id: Persistent job identifier.

    Returns:
        Current job state after any dispatch.

    Raises:
        HTTPException: If the job is missing or queue submission fails.
        SQLAlchemyError: If job storage fails.
    """
    store = JobStore(project_id)
    try:
        job = store.retry(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "Job not found") from None
    if job.status in {"queued", "running"}:
        dispatch_job(project_id, job_id, store)
    return store.get(job_id)
