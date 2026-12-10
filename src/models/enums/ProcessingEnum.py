from enum import Enum


class ProcessingEnum(str, Enum):

    # PDF Documents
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