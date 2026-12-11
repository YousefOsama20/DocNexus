import json

from langchain_core.documents import Document


def load_json(file_path: str) -> list[Document]:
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
