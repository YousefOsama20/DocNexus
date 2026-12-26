from typing import Any

from pydantic import BaseModel, Field


class TableCell(BaseModel):
    """Describe a physical table cell and its source location.

    Attributes:
        row: Zero-based starting row.
        column: Zero-based starting column.
        value: Extracted content, if available.
        row_span: Number of rows occupied.
        column_span: Number of columns occupied.
        coordinate: Optional source address such as A1.
        formula: Original formula, if available.
        bounding_box: Optional source-space bounds.
    """

    row: int = Field(ge=0)
    column: int = Field(ge=0)
    value: Any = None
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    coordinate: str | None = None
    formula: Any = None
    bounding_box: list[float] | None = None


class ExtractedTable(BaseModel):
    """Describe a table within one loader record.

    Attributes:
        table_index: Zero-based position in the record.
        row_count: Grid height in rows.
        column_count: Grid width in columns.
        cells: Extracted cells with their spans.
        bounding_box: Optional outer bounds in source coordinates.
    """

    table_index: int = Field(ge=0)
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    cells: list[TableCell]
    bounding_box: list[float] | None = None
