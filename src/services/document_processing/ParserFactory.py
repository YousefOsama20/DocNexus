from pathlib import Path

from models.enums.ProcessingEnum import ProcessingEnumGroup

from .BaseParser import FileParser
from .parsers.CSVParser import load_csv
from .parsers.EmailParser import load_eml, load_msg
from .parsers.ExcelParser import load_xls, load_xlsx
from .parsers.HTMLParser import load_html
from .parsers.ImageParser import load_image
from .parsers.JSONParser import load_json
from .parsers.PDFParser import load_pdf
from .parsers.PowerPointParser import load_pptx
from .parsers.TextParser import load_text
from .parsers.WordParser import load_word
from .parsers.XMLParser import load_xml


_LOADERS = {
    **{extension.value: load_image for extension in ProcessingEnumGroup.IMAGE.value},
    ".csv": load_csv,
    ".docx": load_word,
    ".eml": load_eml,
    ".htm": load_html,
    ".html": load_html,
    ".json": load_json,
    ".md": load_text,
    ".msg": load_msg,
    ".pdf": load_pdf,
    ".pptx": load_pptx,
    ".txt": load_text,
    ".xls": load_xls,
    ".xlsx": load_xlsx,
    ".xml": load_xml,
}


def get_parser(file_path: str) -> FileParser | None:
    """Select a document loader from the case-insensitive final suffix.

    Args:
        file_path: Path to bind to the selected loader.

    Returns:
        A bound file parser, or None if no loader is registered for the suffix.

    Examples:
        >>> get_parser("notes.unknown") is None
        True
    """
    loader = _LOADERS.get(Path(file_path).suffix.lower())
    return FileParser(file_path, loader) if loader else None
