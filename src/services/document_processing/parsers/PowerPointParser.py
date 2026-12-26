from ..Tables import ppt_table
from langchain_core.documents import Document
from pptx import Presentation
from pptx.shapes.group import GroupShape


def _slide_shapes(shapes):
    """Walk slide shapes and expand nested groups in place.

    Args:
        shapes: Iterable of shapes on a slide or in a group.

    Yields:
        Individual non-group shapes in traversal order.
    """
    for shape in shapes:
        if isinstance(shape, GroupShape):
            yield from _slide_shapes(shape.shapes)
        else:
            yield shape


def load_pptx(file_path: str) -> list[Document]:
    """Extract text and tables from PowerPoint slides and grouped shapes.

    Args:
        file_path: Path to the PPTX file.

    Returns:
        One document per slide with rendered text, a one-based slide number, and table
        rows.

    Raises:
        PackageNotFoundError: If python-pptx cannot locate the presentation package.
    """
    presentation = Presentation(file_path)
    documents = []
    for index, slide in enumerate(presentation.slides, start=1):
        texts = []
        tables = []
        extracted_tables = []
        for shape in _slide_shapes(slide.shapes):
            if shape.has_text_frame:
                texts.append(shape.text)
            if shape.has_table:
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                extracted_tables.append(ppt_table(shape.table, len(tables)).model_dump(mode='json'))
                tables.append(rows)
                texts.extend(" | ".join(row) for row in rows)

        documents.append(
            Document(
                page_content="\n".join(texts),
                metadata={
                    "source": file_path,
                    "format": "pptx",
                    "slide_number": index,
                    "tables": tables,
                    "extracted_tables": extracted_tables,
                },
            )
        )
    return documents
