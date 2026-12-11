from defusedxml import ElementTree
from langchain_core.documents import Document


def load_xml(file_path: str) -> list[Document]:
    tree = ElementTree.parse(
        file_path, forbid_dtd=True, forbid_entities=True, forbid_external=True
    )
    root = tree.getroot()
    return [
        Document(
            page_content=ElementTree.tostring(root, encoding="unicode"),
            metadata={
                "source": file_path,
                "format": "xml",
                "root_tag": root.tag,
                "attributes": root.attrib,
            },
        )
    ]
