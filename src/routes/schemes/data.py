from pydantic import BaseModel, Field, model_validator

from models.enums.DocumentKind import DocumentKind

from .nlp import StorageName


class ProcessRequest(BaseModel):
    """Specify the source and chunking options for file processing.

    Attributes:
        file_id: Stored filename returned by upload.
        document_type: Caller-selected type for this processing run.
        chunk_size: Positive target length in characters.
        overlap_size: Nonnegative overlap strictly smaller than chunk_size.
        do_reset: Legacy reset option ignored by processing and job identity.
    """
    file_id: StorageName
    document_type: DocumentKind = DocumentKind.DOCUMENT
    chunk_size: int = Field(default=100, gt=0)
    overlap_size: int = Field(default=20, ge=0)
    do_reset: int | None = 0

    @model_validator(mode='after')
    def check_overlap(self):
        """Validate the overlap against the chunk size.

        Returns:
            Validated request instance.

        Raises:
            ValueError: If overlap is greater than or equal to chunk size.
        """
        if self.overlap_size >= self.chunk_size:
            raise ValueError('Overlap must be smaller than chunk size')
        return self
