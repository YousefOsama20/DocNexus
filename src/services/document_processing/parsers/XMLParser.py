from defusedxml import ElementTree
from langchain_core.documents import Document


def load_xml(file_path: str) -> list[Document]:
    """Parse XML with DTDs, entities, and external references disabled.

    Args:
        file_path: Path to the XML file.

    Returns:
        A one-document list with reserialized XML, the root tag, and its attributes.

    Raises:
        OSError: If the file cannot be opened or read.
        ParseError: If the XML is malformed.
        DefusedXmlException: If the input contains a prohibited DTD, entity, or external
            reference.
    """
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
