from langchain_core.documents import Document
from pptx import Presentation
from pptx.shapes.group import GroupShape


def _slide_shapes(shapes):
    for shape in shapes:
        if isinstance(shape, GroupShape):
            yield from _slide_shapes(shape.shapes)
        else:
            yield shape


def load_pptx(file_path: str) -> list[Document]:
    presentation = Presentation(file_path)
    documents = []
    for index, slide in enumerate(presentation.slides, start=1):
        texts = []
        tables = []
        for shape in _slide_shapes(slide.shapes):
            if shape.has_text_frame:
                texts.append(shape.text)
            if shape.has_table:
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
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
                },
            )
        )
    return documents
