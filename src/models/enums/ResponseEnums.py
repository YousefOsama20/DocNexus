from enum import Enum

class ResponseSignal(Enum):

    """Enumerate response values for upload validation, storage, and processing."""
    FILE_VALIDATED_SUCCESS = "file_validate_successfully"
    FILE_TYPE_NOT_SUPPORTED = "file_type_not_supported"
    FILE_SIZE_EXCEEDED = "file_size_exceeded"
    FILE_EMPTY = "file_empty"
    FILE_TYPE_MISMATCH = "file_type_mismatch"
    FILE_CORRUPTED = "file_corrupted"
    FILE_PASSWORD_PROTECTED = "file_password_protected"
    FILE_NOT_FOUND = "file_not_found"
    FILE_UPLOAD_SUCCESS = "file_upload_success"
    FILE_UPLOAD_FAILED = "file_upload_failed"
    PROCESSING_SUCCESS = "processing_success"
    PROCESSING_FAILED = "processing_failed"
