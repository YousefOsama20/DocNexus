import csv

from langchain_core.documents import Document


def load_csv(file_path: str) -> list[Document]:
    """Parse CSV rows while retaining their decoded field strings.

    Args:
        file_path: Path to a UTF-8 CSV, optionally beginning with a byte-order mark.

    Returns:
        A one-document list containing rows rendered as text, the original field
        strings, and the row count.

    Raises:
        OSError: If the file cannot be opened or read.
        UnicodeDecodeError: If the file contains invalid UTF-8.
        csv.Error: If the CSV reader rejects the input.
    """
    with open(file_path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file, strict=True))

    return [
        Document(
            page_content="\n".join(" | ".join(row) for row in rows),
            metadata={
                "source": file_path,
                "format": "csv",
                "rows": rows,
                "row_count": len(rows),
            },
        )
    ]
