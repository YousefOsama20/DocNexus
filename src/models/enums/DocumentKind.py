from enum import Enum


class DocumentKind(str, Enum):
    """Document type chosen by the caller, independent of the uploaded file format."""

    PASSPORT = "passport"
    NATIONAL_ID_CARD = "national_id_card"
    CUSTOM_DOCUMENT = "custom_document"
    DOCUMENT = "document"
