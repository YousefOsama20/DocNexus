import logging

import aiofiles
from fastapi import APIRouter, Depends, UploadFile, status
from fastapi.responses import JSONResponse

from helpers.config import get_settings, Settings
from controllers import DataController, ProjectController, ProcessController
from models import ResponseSignal
from .schemes.data import ProcessRequest

logger = logging.getLogger(f"docnexus.{__name__}")

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
)

@data_router.post("/upload/{project_id}")
async def upload_data(project_id: str, file: UploadFile,
                      app_settings: Settings = Depends(get_settings)):
        
    
    # validate the file properties
    """Store a validated multipart upload under the project directory.

    Validate the reported MIME type and size before streaming to disk. A write failure
    is logged and may leave a partial file.

    Args:
        project_id: Identifier used to select the project storage directory.
        file: Multipart upload, including its reported filename, type, and size.
        app_settings: Injected settings used to choose the stream read size.

    Returns:
        A JSON response with a success signal and file identifier, or HTTP 400 with a
        rejection or write-failure signal.

    Raises:
        OSError: If destination allocation fails before the streaming error handler.

    Notes:
        This handler relies on surrounding deployment controls for access restrictions.
    """
    data_controller = DataController()

    is_valid, result_signal = data_controller.validate_uploaded_file(file=file)

    if not is_valid:
        logger.warning(
            "Upload rejected project_id=%r content_type=%r size_bytes=%s reason=%s",
            project_id, file.content_type, file.size, result_signal,
        )
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": result_signal
            }
        )

    project_dir_path = ProjectController().get_project_path(project_id=project_id)
    file_path, file_id = data_controller.generate_unique_filepath(
        orig_file_name=file.filename,
        project_id=project_id
    )

    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                await f.write(chunk)
    except Exception:
        logger.exception("Upload failed project_id=%r file_id=%r", project_id, file_id)

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.FILE_UPLOAD_FAILED.value
            }
        )

    logger.info(
        "Upload completed project_id=%r file_id=%r size_bytes=%s",
        project_id, file_id, file.size,
    )
    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
            "file_id": file_id,
        }
    )

@data_router.post("/process/{project_id}")
def process_endpoint(project_id: str, process_request: ProcessRequest):

    """Parse an uploaded file and return document chunks.

    Args:
        project_id: Identifier of the project that contains the upload.
        process_request: Request containing the file identifier, chunk size, and
            overlap.

    Returns:
        Document chunks for FastAPI to serialize, or an HTTP 400 response if processing
        produces no chunks.

    Raises:
        OSError: If project storage or the selected file cannot be opened.
        ValueError: If parsing or chunking rejects an input.

    Notes:
        This handler relies on surrounding deployment controls for access restrictions.
    """
    file_id = process_request.file_id
    chunk_size = process_request.chunk_size
    overlap_size = process_request.overlap_size

    process_controller = ProcessController(project_id=project_id)
    file_chunks = process_controller.process_file(
        file_id=file_id,
        chunk_size=chunk_size,
        overlap_size=overlap_size,
    )

    if file_chunks is None or len(file_chunks) == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.PROCESSING_FAILED.value
            }
        )

    return file_chunks
