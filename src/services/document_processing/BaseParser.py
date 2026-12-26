import logging

from .Tables import add_tables
from collections.abc import Callable

from langchain_core.documents import Document


logger = logging.getLogger(f"docnexus.{__name__}")


class FileParser:
    """Bind a source path to its format-specific document loader.

    Attributes:
        file_path: Path passed to the loader when parsing.
        loader: Callable that produces documents from a path.
    """
    def __init__(self, file_path: str, loader: Callable[[str], list[Document]]):
        """Bind the file path and loader for a later parsing operation.

        Args:
            file_path: Path of the source document.
            loader: Callable accepting the path and returning parsed documents.
        """
        self.file_path = file_path
        self.loader = loader

    def load(self) -> list[Document]:
        """Run the bound loader and log the number of documents produced.

        Returns:
            The document list produced by the loader.

        Notes:
            Loader exceptions propagate to the caller.
        """
        documents = self.loader(self.file_path)
        for document in documents:
            add_tables(document)
        logger.debug(
            "Parser completed parser=%s documents=%d",
            getattr(self.loader, "__name__", type(self.loader).__name__),
            len(documents),
        )
        return documents
