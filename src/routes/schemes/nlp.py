from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from models.enums.DocumentKind import DocumentKind

StorageName = Annotated[str, Field(min_length=1, max_length=255, pattern=r"^[^/\\:\x00-\x1f]*[^/\\:\x00-\x1f. ]$")]


class NLPFileRequest(BaseModel):
    """Select a stored upload for preprocessing.

    Attributes:
        file_id: Returned filename with no path components.
        document_type: Caller-selected type for this upload.
    """

    model_config = ConfigDict(extra="forbid")
    file_id: StorageName
    document_type: DocumentKind = DocumentKind.DOCUMENT


class NLPTextRequest(BaseModel):
    """Supply one raw text record for preprocessing.

    Attributes:
        text: Text to annotate.
        document_id: Evidence identifier of 1 to 255 characters, defaulting to inline.
    """

    model_config = ConfigDict(extra="forbid")
    text: str
    document_id: str = Field(default="inline", min_length=1, max_length=255)
