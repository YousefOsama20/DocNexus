from typing import Any

from pydantic import BaseModel, Field


class TableCell(BaseModel):
    """A zero-based cell position with optional merge and source geometry."""

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    value: Any = None
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    coordinate: str | None = None
    formula: Any = None
    bounding_box: list[float] | None = None


class ExtractedTable(BaseModel):
    """A table located within a parser record."""

    table_index: int = Field(ge=0)
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    cells: list[TableCell]
    bounding_box: list[float] | None = None
