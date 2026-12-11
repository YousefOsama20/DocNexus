from collections.abc import Callable

from langchain_core.documents import Document


class FileParser:
    def __init__(self, file_path: str, loader: Callable[[str], list[Document]]):
        self.file_path = file_path
        self.loader = loader

    def load(self) -> list[Document]:
        return self.loader(self.file_path)
