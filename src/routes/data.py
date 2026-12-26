import hashlib
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import aiofiles
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from helpers.config import Settings, get_settings
from controllers import DataController, ProjectController, ProcessController
from models import ResponseSignal
from services.document_processing.UploadValidation import InvalidUpload, validate_payload
from .schemes.data import ProcessRequest
from services.document_processing.Jobs import JobStore
from models.schemas.ProcessingJob import ProcessingJob
from .schemes.nlp import StorageName

logger = logging.getLogger(f"docnexus.{__name__}")
data_router = APIRouter(prefix="/api/v1/data", tags=["api_v1", "data"])


def metadata_db(project: Path):
    """Open the project metadata database and ensure its documents table exists.

    Args:
            project: Project directory containing the SQLite database.

    Returns:
            An open SQLite connection configured to return named rows.
    """
    connection = sqlite3.connect(project / ".documents.sqlite3", timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("""CREATE TABLE IF NOT EXISTS documents (
        file_id TEXT PRIMARY KEY, sha256 TEXT UNIQUE NOT NULL,
        filename TEXT NOT NULL, content_type TEXT NOT NULL, size INTEGER NOT NULL,
        stored_at TEXT NOT NULL, relative_path TEXT NOT NULL
    )""")
    return connection


def store_validated(project, staged, destination, file_id, filename, mime, size, digest):
    """Validate and persist an upload with content-based deduplication.

    Serialize writes using an immediate SQLite transaction and remove the moved
        file if persistence fails.

    Args:
            project: Project storage directory.
            staged: Temporary uploaded file.
            destination: Final storage path.
            file_id: Generated storage identifier.
            filename: Original upload name.
            mime: Declared MIME type.
            size: Number of uploaded bytes.
            digest: SHA-256 digest of the upload.

    Returns:
            A tuple containing the metadata dictionary and a duplicate flag.

    Raises:
            InvalidUpload: If payload validation fails.
            OSError: If the storage operation fails.
            sqlite3.Error: If database persistence fails.
    """
    validate_payload(staged, mime)
    with closing(metadata_db(project)) as db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute("SELECT * FROM documents WHERE sha256 = ?", (digest,)).fetchone()
        if prior and (project / prior["relative_path"]).is_file():
            return dict(prior), True
        if prior:
            db.execute("DELETE FROM documents WHERE sha256 = ?", (digest,))
        record = (file_id, digest, filename, mime, size,
                  datetime.now(timezone.utc).isoformat(), str(destination.relative_to(project)))
        moved = False
        try:
            db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)", record)
            staged.replace(destination)
            moved = True
            db.commit()
        except BaseException:
            if moved:
                destination.unlink(missing_ok=True)
            raise
        return dict(db.execute("SELECT * FROM documents WHERE file_id = ?", (file_id,)).fetchone()), False


@data_router.post("/upload/{project_id}")
async def upload_data(project_id: StorageName, file: UploadFile,
                      app_settings: Settings = Depends(get_settings)):
    """Stream, validate, hash, and store a document in project storage.

    Enforce configured size limits while reading chunks and deduplicate
        validated content. Close the upload after staging begins.

    Args:
            project_id: Validated project storage name.
            file: Incoming multipart upload.
            app_settings: Application upload limits and chunk size.

    Returns:
            Upload metadata with the file ID, digest, and duplicate flag, or a
            400 JSON error response.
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
            )
        return {"signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
                "file_id": record["file_id"], "sha256": record["sha256"],
                "duplicate": duplicate}
    except InvalidUpload as error:
        return JSONResponse(status_code=400, content={"signal": str(error)})
    except Exception as error:
        logger.error("Upload failed error_type=%s", type(error).__name__)
        return JSONResponse(status_code=400, content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value})
    finally:
        await file.close()


@data_router.get("/documents/{project_id}/{file_id}")
def document_metadata(project_id: StorageName, file_id: StorageName):
    """Retrieve persisted upload metadata for a project document.

    Args:
            project_id: Validated project storage name.
            file_id: Validated stored file identifier.

    Returns:
            A metadata dictionary or a 404 JSON response.
    """
    project = Path(ProjectController().get_project_path(project_id))
    with closing(metadata_db(project)) as db:
        record = db.execute("SELECT * FROM documents WHERE file_id = ?", (file_id,)).fetchone()
    if record is None:
        return JSONResponse(status_code=404, content={"signal": ResponseSignal.FILE_NOT_FOUND.value})
    return dict(record)


@data_router.post("/process/{project_id}")
def process_endpoint(project_id: StorageName, process_request: ProcessRequest):
    """Parse and chunk an uploaded document synchronously.

    Args:
            project_id: Validated project storage name.
            process_request: File identifier and chunking options.

    Returns:
            Document chunks, or a JSON error response for missing files or
            processing failures.
    """
    controller = ProcessController(project_id)
    try:
        loader = controller.get_file_loader(process_request.file_id)
        if loader is None or not Path(loader.file_path).is_file():
            return JSONResponse(status_code=404, content={"signal": ResponseSignal.FILE_NOT_FOUND.value})
        chunks = controller.process_file(
            file_id=process_request.file_id, chunk_size=process_request.chunk_size,
            overlap_size=process_request.overlap_size,
        )
    except Exception as error:
        logger.error("Processing failed error_type=%s", type(error).__name__)
        return JSONResponse(status_code=422, content={"signal": ResponseSignal.PROCESSING_FAILED.value})
    if not chunks:
        return JSONResponse(status_code=400, content={"signal": ResponseSignal.PROCESSING_FAILED.value})
    return chunks

def dispatch_job(project_id, job_id, store):
    """Dispatch a persistent job to Celery or execute it synchronously.

    Args:
            project_id: Project storage identifier.
            job_id: Persistent job identifier.
            store: Project job store.

    Raises:
            HTTPException: If asynchronous queue submission fails.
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
    """Create or reuse a persistent processing job and dispatch eligible work.

    Args:
            project_id: Validated project storage name.
            request: File identifier and processing options.

    Returns:
            The current processing job record.

    Raises:
            HTTPException: If the upload is missing or the queue is
            unavailable.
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
    """Retrieve the current state and available result of a processing job.

    Args:
            project_id: Validated project storage name.
            job_id: Persistent job identifier.

    Returns:
            The processing job record.

    Raises:
            HTTPException: If the job is missing.
    """
    try:
        return JobStore(project_id).get(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "Job not found") from None


@data_router.post("/jobs/{project_id}/{job_id}/retry", response_model=ProcessingJob)
def retry_job(project_id: StorageName, job_id: str):
    """Requeue a failed job and dispatch it when eligible.

    Args:
            project_id: Validated project storage name.
            job_id: Persistent job identifier.

    Returns:
            The current processing job record.

    Raises:
            HTTPException: If the job is missing or the queue is unavailable.
    """
    store = JobStore(project_id)
    try:
        job = store.retry(job_id)
    except FileNotFoundError:
        raise HTTPException(404, "Job not found") from None
    if job.status in {"queued", "running"}:
        dispatch_job(project_id, job_id, store)
    return store.get(job_id)
