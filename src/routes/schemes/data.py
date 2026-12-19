from pydantic import BaseModel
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
    file_id: str
    chunk_size: Optional[int] = 100
    overlap_size: Optional[int] = 20
    do_reset: Optional[int] = 0
