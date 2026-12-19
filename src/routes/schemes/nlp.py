from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


StorageName = Annotated[str, Field(min_length=1, max_length=255, pattern=r"^[^/\\:\x00-\x1f]*[^/\\:\x00-\x1f. ]$")]


class NLPFileRequest(BaseModel):
    """Select a stored upload by its returned filename."""

    model_config = ConfigDict(extra="forbid")
    file_id: StorageName


class NLPTextRequest(BaseModel):
    """Supply one raw text record and an optional evidence identifier."""

    model_config = ConfigDict(extra="forbid")
    text: str
    document_id: str = Field(default="inline", min_length=1, max_length=255)
