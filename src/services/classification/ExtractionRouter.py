from models.enums.DocumentTypeEnum import KNOWN
from models.enums.DocumentTypeEnum import DocumentTypeEnum as DocumentType

ROUTES = {kind: f"{kind}_extractor" for kind in KNOWN}


def get_extraction_route(
    document_type: DocumentType | str, requires_review: bool = False
) -> str:
    """Select an extraction destination.

    Args:
        document_type: Document type or serialized label.
        requires_review: Whether manual review overrides the predicted type.

    Returns:
        Extractor name for a known accepted type or manual_review.
    """
    return (
        "manual_review"
        if requires_review
        else ROUTES.get(document_type, "manual_review")
    )
