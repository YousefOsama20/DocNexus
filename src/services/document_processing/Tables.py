from models.schemas.ExtractedTable import ExtractedTable, TableCell
from openpyxl.utils.cell import coordinate_to_tuple, range_boundaries


def grid(rows, index=0):
    """Represent a ragged grid as physical table cells.

    Args:
        rows: Rows of cell values.
        index: Zero-based table index.

    Returns:
        Table with zero-based cell positions and the widest row as its column count.

    Raises:
        ValidationError: If the table index is negative.
    """
    return ExtractedTable(
        table_index=index, row_count=len(rows),
        column_count=max(map(len, rows), default=0),
        cells=[TableCell(row=r, column=c, value=value)
               for r, row in enumerate(rows) for c, value in enumerate(row)],
    )


def spreadsheet(metadata):
    """Convert XLSX metadata to a table with formulas and merge spans.

    Args:
        metadata: Worksheet rows, coordinates, merged ranges and dimensions.

    Returns:
        Table with zero-based cell positions and merged regions anchored at their top
        left.

    Raises:
        KeyError: If required worksheet or cell fields are absent.
        ValueError: If a range or cell address is invalid.
    """
    cells = {}
    for row in metadata["rows"]:
        for cell in row:
            r, c = coordinate_to_tuple(cell["coordinate"])
            cells[r - 1, c - 1] = TableCell(
                row=r - 1, column=c - 1, value=cell["value"],
                coordinate=cell["coordinate"],
                formula=cell["value"] if cell["data_type"] == "f" else None,
            )
    for merged in metadata["merged_cells"]:
        left, top, right, bottom = range_boundaries(merged)
        key = top - 1, left - 1
        cell = cells.setdefault(key, TableCell(row=key[0], column=key[1]))
        cell.row_span = bottom - top + 1
        cell.column_span = right - left + 1
    return ExtractedTable(table_index=0, row_count=metadata["max_row"],
                          column_count=metadata["max_column"], cells=list(cells.values()))


def word_table(table):
    """Combine repeated references to merged Word cells.

    Args:
        table: python-docx table.

    Returns:
        Table with one cell per underlying XML cell and inferred row and column spans.
    """
    cells = {}
    for r, row in enumerate(table.rows):
        for c, cell in enumerate(row.cells, start=row.grid_cols_before):
            key = cell._tc
            if key not in cells:
                cells[key] = TableCell(row=r, column=c, value=cell.text)
            origin = cells[key]
            origin.row_span = max(origin.row_span, r - origin.row + 1)
            origin.column_span = max(origin.column_span, c - origin.column + 1)
    return ExtractedTable(table_index=0, row_count=len(table.rows),
                          column_count=len(table.columns), cells=list(cells.values()))


def ppt_table(table, index):
    """Extract PowerPoint cells and omit covered merge positions.

    Args:
        table: python-pptx table.
        index: Zero-based table index.

    Returns:
        Table containing merge origins and spans.
    """
    cells = [
        TableCell(row=r, column=c, value=cell.text,
                  row_span=cell.span_height, column_span=cell.span_width)
        for r, row in enumerate(table.rows) for c, cell in enumerate(row.cells)
        if not cell.is_spanned
    ]
    return ExtractedTable(table_index=index, row_count=len(table.rows),
                          column_count=len(table.columns), cells=cells)


def pdf_tables(page):
    # PyMuPDF table detection follows displayed rotation. Use native page axes
    # so table cells and other PDF evidence share the same coordinates.
    """Detect digital PDF tables in native page coordinates.

    Args:
        page: Open PyMuPDF page.

    Returns:
        JSON-compatible table dictionaries with cell spans and bounding boxes.

    Notes:
        Temporarily clear page rotation, infer spans from cell edges and restore
        rotation even if extraction fails.
    """
    rotation = page.rotation
    try:
        if rotation:
            page.set_rotation(0)
        tables = []
        for index, table in enumerate(page.find_tables().tables):
            values = table.extract()
            boxes = [box for row in table.rows for box in row.cells if box is not None]
            x_edges = sorted({round(edge, 2) for box in boxes for edge in (box[0], box[2])})
            y_edges = sorted({round(edge, 2) for box in boxes for edge in (box[1], box[3])})
            cells = []
            for r, row in enumerate(table.rows):
                for c, box in enumerate(row.cells):
                    if box is None:
                        continue
                    x0, y0, x1, y1 = map(lambda x: round(x, 2), box)
                    cells.append(TableCell(
                        row=r, column=c, value=values[r][c], bounding_box=list(box),
                        row_span=min(table.row_count - r, 1 + sum(y0 < edge < y1 for edge in y_edges)),
                        column_span=min(table.col_count - c, 1 + sum(x0 < edge < x1 for edge in x_edges)),
                    ))
            tables.append(ExtractedTable(
                table_index=index, row_count=table.row_count, column_count=table.col_count,
                cells=cells, bounding_box=list(table.bbox),
            ).model_dump(mode="json"))
        return tables
    finally:
        if rotation:
            page.set_rotation(rotation)


def add_tables(document):
    """Populate missing extracted table metadata in place.

    Args:
        document: Parsed document with format-specific metadata.

    Raises:
        KeyError: If required spreadsheet or CSV fields are missing.

    Notes:
        Preserve existing tables. Convert spreadsheet, CSV, PowerPoint and HTML data or
        assign an empty list for other formats.
    """
    metadata = document.metadata
    if "extracted_tables" in metadata:
        return
    kind = metadata.get("format")
    tables = []
    if kind == "xlsx":
        tables = [spreadsheet(metadata)]
    elif kind in {"xls", "csv"}:
        tables = [grid(metadata["rows"])]
    elif kind in {"pptx", "html"}:
        tables = [grid(rows, index) for index, rows in enumerate(metadata.get("tables", []))]
    metadata["extracted_tables"] = [table.model_dump(mode="json") for table in tables]
