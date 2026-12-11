import logging
from collections.abc import Callable

from langchain_core.documents import Document


logger = logging.getLogger(f"docnexus.{__name__}")


class FileParser:
    def __init__(self, file_path: str, loader: Callable[[str], list[Document]]):
        self.file_path = file_path
        self.loader = loader

    def load(self) -> list[Document]:
        documents = self.loader(self.file_path)
        logger.debug(
            "Parser completed parser=%s documents=%d",
            getattr(self.loader, "__name__", type(self.loader).__name__),
            len(documents),
        )
        return documents
