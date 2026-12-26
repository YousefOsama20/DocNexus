from ..Tables import word_table
from docx import Document as WordDocument
from docx.text.paragraph import Paragraph
from docx.table import Table
from langchain_core.documents import Document


def load_word(file_path: str)-> list[Document]:

    """Extract top-level paragraphs and tables in document order.

    Args:
        file_path: Path to the DOCX file.

    Returns:
        One document per paragraph or table, with its position and style or row
        metadata.

    Raises:
        PackageNotFoundError: If python-docx cannot locate the Word package.
    """
    word = WordDocument(file_path)
    documents = []

    for index, item in enumerate(word.iter_inner_content()):

        if isinstance(item, Paragraph):

            documents.append(
                Document(
                    page_content=item.text,
                    metadata={
                        "source": file_path,
                        "format": "docx",
                        "type": "paragraph",
                        "index": index,
                        "style": item.style.name
                    }
                )
            )

        elif isinstance(item, Table):

            rows = [
                [cell.text for cell in row.cells]
                for row in item.rows
            ]

            documents.append(
                Document(
                    page_content="\n".join(
                        " | ".join(row) for row in rows
                    ),
                    metadata={
                        "source": file_path,
                        "format": "docx",
                        "type": "table",
                        "index": index,
                        "rows": rows,
                        "extracted_tables": [word_table(item).model_dump(mode="json")]
                    }
                )
            )

    return documents