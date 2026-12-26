from pydantic import BaseModel, Field, model_validator
from .nlp import StorageName
from typing import Optional

class ProcessRequest(BaseModel):
    """Represent the request body for uploaded-file processing.

    Attributes:
        file_id: Stored file identifier returned by the upload endpoint.
        chunk_size: Optional target chunk length in characters, defaulting to 100.
        overlap_size: Optional target overlap in characters, defaulting to 20.
        do_reset: Optional reset field, defaulting to zero. Currently unused by the
            endpoint.
    """
    file_id: StorageName
    chunk_size: int = Field(default=100, gt=0)
    overlap_size: int = Field(default=20, ge=0)
    do_reset: Optional[int] = 0

    @model_validator(mode='after')
    def check_overlap(self):
        """Validate that chunk overlap is strictly smaller than chunk size.

        Returns:
                The validated request instance.

        Raises:
                ValueError: If overlap is greater than or equal to chunk size.
        """
        if self.overlap_size >= self.chunk_size:
            raise ValueError('Overlap must be smaller than chunk size')
        return self
