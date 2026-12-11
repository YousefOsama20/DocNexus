import logging

import pymupdf
from langchain_core.documents import Document


logger = logging.getLogger(f"docnexus.{__name__}")


def load_pdf(file_path: str) -> list[Document]:


    documents = []
    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):

            logger.debug("Reading PDF page=%d pages=%d", page_number, len(pdf))

            text = page.get_text("text", sort=True)

            blocks = [
                {
                    "text": block[4],
                    "bounding_box": list(block[:4])
                }
                for block in page.get_text("blocks")
                if block[6] == 0
            ] 

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "format": "pdf",
                        "page_number": page_number,
                        "page_count": len(pdf),
                        "width": page.rect.width,
                        "height": page.rect.height,
                        "text_blocks": blocks,
                        "document_metadata": pdf.metadata,
                        "needs_ocr_review": (
                            not text.strip()
                            or bool(page.get_image_info())
                        )
                    }
                )
            )

    return documents
