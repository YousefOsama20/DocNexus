import csv

from langchain_core.documents import Document


def load_csv(file_path: str) -> list[Document]:
    with open(file_path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))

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
