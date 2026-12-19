import json

from langchain_core.documents import Document


def load_json(file_path: str) -> list[Document]:
    """Parse JSON and retain its decoded structure in metadata.

    Args:
        file_path: Path to a UTF-8 JSON file, optionally beginning with a byte-order
            mark.

    Returns:
        A one-document list with indented Unicode text, the decoded value, and its
        Python type name.

    Raises:
        OSError: If the file cannot be opened or read.
        UnicodeDecodeError: If the file contains invalid UTF-8.
        json.JSONDecodeError: If the file contains invalid JSON.
    """
    with open(file_path, encoding="utf-8-sig") as file:
        data = json.load(file)

    return [
        Document(
            page_content=json.dumps(data, ensure_ascii=False, indent=2),
            metadata={
                "source": file_path,
                "format": "json",
                "structure_type": type(data).__name__,
                "structured_data": data,
            },
        )
    ]
