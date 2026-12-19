import openpyxl
import xlrd
from langchain_core.documents import Document
from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula


def load_xlsx(file_path: str) -> list[Document]:
    """Parse XLSX worksheets with cell-level metadata.

    Include hidden worksheets, keep formula definitions, and retain merged ranges. Skip
    cells whose value is None and close the workbook after iteration.

    Args:
        file_path: Path to the XLSX workbook.

    Returns:
        One document per worksheet, containing text rows, cell coordinates and types,
        dimensions, and visibility state.

    Raises:
        OSError: If the workbook cannot be opened or read.
        BadZipFile: If the XLSX container is invalid.
    """
    documents = []
    workbook = openpyxl.load_workbook(file_path, data_only=False, keep_links=False)
    try:
        for sheet in workbook.worksheets:
            rows = []
            text_rows = []
            for row in sheet.iter_rows():
                cells = []
                for cell in row:
                    value = cell.value
                    if value is None:
                        continue
                    if isinstance(value, ArrayFormula):
                        value = value.text
                    elif isinstance(value, DataTableFormula):
                        value = dict(value)
                    cells.append(
                        {"coordinate": cell.coordinate, "value": value, "data_type": cell.data_type}
                    )
                rows.append(cells)
                text_rows.append(
                    " | ".join(f"{cell['coordinate']}: {cell['value']}" for cell in cells)
                )

            documents.append(
                Document(
                    page_content="\n".join(text_rows),
                    metadata={
                        "source": file_path,
                        "format": "xlsx",
                        "sheet_name": sheet.title,
                        "sheet_state": sheet.sheet_state,
                        "max_row": sheet.max_row,
                        "max_column": sheet.max_column,
                        "merged_cells": sorted(str(item) for item in sheet.merged_cells.ranges),
                        "rows": rows,
                    },
                )
            )
    finally:
        workbook.close()

    return documents


def load_xls(file_path: str) -> list[Document]:
    """Parse worksheets from a legacy XLS workbook.

    Args:
        file_path: Path to the XLS workbook.

    Returns:
        One document per worksheet with rendered rows, underlying cell values, and row
        and column counts.

    Raises:
        OSError: If the workbook cannot be opened or read.
        XLRDError: If xlrd rejects the workbook format.
    """
    documents = []
    workbook = xlrd.open_workbook(file_path)
    try:
        for sheet in workbook.sheets():
            rows = [sheet.row_values(index) for index in range(sheet.nrows)]
            documents.append(
                Document(
                    page_content="\n".join(" | ".join(map(str, row)) for row in rows),
                    metadata={
                        "source": file_path,
                        "format": "xls",
                        "sheet_name": sheet.name,
                        "row_count": sheet.nrows,
                        "column_count": sheet.ncols,
                        "rows": rows,
                    },
                )
            )
    finally:
        workbook.release_resources()

    return documents
