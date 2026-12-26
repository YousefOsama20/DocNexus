"""Evaluate extracted table cells against a JSON manifest of labeled records."""

import argparse
import json
from pathlib import Path

from models.schemas.ExtractedTable import ExtractedTable
from .ParserFactory import get_parser


def cell_keys(tables):
    """Build unique comparison keys for table cells.

    Args:
        tables: Pairs of record identifiers and raw table data.

    Returns:
        Set of tuples containing record, table index, cell coordinates, spans and
        serialized values.

    Raises:
        ValidationError: If a table violates the extraction schema.
    """
    return {
        (record, table.table_index, cell.row, cell.column, cell.row_span, cell.column_span,
         json.dumps(cell.value, ensure_ascii=False, sort_keys=True, default=str))
        for record, raw_table in tables
        for table in [ExtractedTable.model_validate(raw_table)]
        for cell in table.cells
    }


def score_tables(expected, actual):
    """Measure exact cell matches including merge spans.

    Args:
        expected: Labeled record and table pairs.
        actual: Extracted record and table pairs.

    Returns:
        Dictionary of expected, actual and matched cell counts, precision, recall and
        F1.

    Raises:
        ValidationError: If either input contains an invalid table.

    Notes:
        Two empty cell sets score one for all three metrics.
    """
    expected_cells, actual_cells = cell_keys(expected), cell_keys(actual)
    matches = len(expected_cells & actual_cells)
    precision = matches / len(actual_cells) if actual_cells else float(not expected_cells)
    recall = matches / len(expected_cells) if expected_cells else float(not actual_cells)
    return {
        "expected_cells": len(expected_cells), "actual_cells": len(actual_cells),
        "matched_cells": matches, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def main():
    """Print one JSON table score per file in a command-line manifest.

    Raises:
        SystemExit: If argument parsing fails or help is requested.
        ValueError: If a file has no registered parser or the manifest contains invalid
            JSON.
        OSError: If a required file cannot be read.
        KeyError: If a required manifest field is absent.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    for sample in json.loads(args.manifest.read_text(encoding="utf-8-sig")):
        path = args.manifest.parent / sample["file"]
        loader = get_parser(str(path))
        if loader is None:
            raise ValueError(f"Unsupported table file: {path}")
        actual = [(index, table) for index, document in enumerate(loader.load())
                  for table in document.metadata.get("extracted_tables", [])]
        expected = [(item["record"], item["table"]) for item in sample["tables"]]
        print(json.dumps({"file": sample["file"], **score_tables(expected, actual)}))


if __name__ == "__main__":
    main()
