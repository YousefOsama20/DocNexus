from enum import Enum


class DocumentTypeEnum(str, Enum):
    """Identify supported business document types and the unknown fallback."""
    def __str__(self):
        """Return the string value of the document type.

        Returns:
            Serialized business label such as invoice or unknown.
        """
        return self.value

    INVOICE = "invoice"
    PURCHASE_ORDER = "purchase_order"
    RECEIPT = "receipt"
    CONTRACT = "contract"
    QUOTATION = "quotation"
    DELIVERY_NOTE = "delivery_note"
    CREDIT_NOTE = "credit_note"
    BANK_STATEMENT = "bank_statement"
    APPLICATION_FORM = "application_form"
    REPORT = "report"
    CORRESPONDENCE = "correspondence"
    UNKNOWN = "unknown"


KNOWN = tuple(t for t in DocumentTypeEnum if t != DocumentTypeEnum.UNKNOWN)
