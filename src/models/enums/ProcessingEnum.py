from enum import Enum


class ProcessingEnum(str, Enum):

    # PDF Documents
    """Enumerate file suffixes used by the processing and storage layers."""
    PDF = ".pdf"

    # Images and Scanned Documents
    PNG = ".png"
    JPG = ".jpg"
    JPEG = ".jpeg"
    TIF = ".tif"
    TIFF = ".tiff"

    # Microsoft Word
    DOC = ".doc"
    DOCX = ".docx"

    # Microsoft Excel
    XLS = ".xls"
    XLSX = ".xlsx"

    # Email Documents
    EML = ".eml"
    MSG = ".msg"

    # Structured Data
    CSV = ".csv"
    JSON = ".json"
    XML = ".xml"

    # Microsoft PowerPoint
    PPTX = ".pptx"

    # HTML Documents
    HTML = ".html"
    HTM = ".htm"

    # Plain Text Documents
    TXT = ".txt"
    MD = ".md"


class ProcessingEnumGroup(Enum):
    """Group file extensions by project storage directory."""
    PDF = (ProcessingEnum.PDF,)
    IMAGE = (
        ProcessingEnum.PNG,
        ProcessingEnum.JPG,
        ProcessingEnum.JPEG,
        ProcessingEnum.TIF,
        ProcessingEnum.TIFF,
    )
    WORD = (ProcessingEnum.DOC, ProcessingEnum.DOCX)
    EXCEL = (ProcessingEnum.CSV, ProcessingEnum.XLS, ProcessingEnum.XLSX)
    EMAIL = (ProcessingEnum.EML, ProcessingEnum.MSG)
    STRUCTURED_DATA = ( ProcessingEnum.JSON, ProcessingEnum.XML)
    POWERPOINT = (ProcessingEnum.PPTX,)
    HTML = (ProcessingEnum.HTML, ProcessingEnum.HTM)
    TEXT = (ProcessingEnum.TXT, ProcessingEnum.MD)

    @classmethod
    def folder_for_extension(cls, extension: str) -> str:
        """Map a file extension to its normalized storage folder.

        Args:
            extension: File suffix, typically including a leading period.

        Returns:
            The lowercase group name, or the lowercase extension if it has no group.
        """
        extension = extension.lower()
        for group in cls:
            if extension in group.value:
                return group.name.lower()
        return extension
