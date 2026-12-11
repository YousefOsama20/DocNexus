from pathlib import Path

from langchain_core.documents import Document


def load_text(file_path: str) -> list[Document]:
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
