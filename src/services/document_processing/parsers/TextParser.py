from pathlib import Path

from langchain_core.documents import Document


def load_text(file_path: str) -> list[Document]:
    """Read plain text or Markdown without interpreting markup.

    Args:
        file_path: Path to a UTF-8 text file, optionally beginning with a byte-order
            mark.

    Returns:
        A one-document list containing the text, its suffix-derived format, and line and
        character counts.

    Raises:
        OSError: If the file cannot be opened or read.
        UnicodeDecodeError: If the file contains invalid UTF-8.
    """
    path = Path(file_path)
    text = path.read_text(encoding="utf-8-sig")
    return [
        Document(
            page_content=text,
            metadata={
                "source": file_path,
                "format": path.suffix.lower()[1:],
                "line_count": len(text.splitlines()),
                "character_count": len(text),
            },
        )
    ]
