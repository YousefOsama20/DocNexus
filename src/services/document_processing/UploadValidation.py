"""Inspect actual file contents before accepting an upload."""

from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import olefile
import pymupdf
from PIL import Image
from models import ResponseSignal

from .ParserFactory import get_parser
from .parsers.PDFParser import _pdf_lock


MIME_TYPES = {
    ".pdf": {"application/pdf"},
    ".docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
    ".xlsx": {"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"},
    ".pptx": {"application/vnd.openxmlformats-officedocument.presentationml.presentation"},
    ".xls": {"application/vnd.ms-excel"},
    ".msg": {"application/vnd.ms-outlook"},
    ".eml": {"message/rfc822"},
    ".txt": {"text/plain"},
    ".md": {"text/plain", "text/markdown"},
    ".csv": {"text/csv", "application/csv", "application/vnd.ms-excel", "text/plain"},
    ".json": {"application/json", "text/json"},
    ".xml": {"application/xml", "text/xml"},
    ".html": {"text/html"},
    ".htm": {"text/html"},
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".tif": {"image/tiff"},
    ".tiff": {"image/tiff"},
}
IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF",
                 ".tiff": "TIFF"}
OFFICE_PARTS = {".docx": "word/document.xml", ".xlsx": "xl/workbook.xml",
                ".pptx": "ppt/presentation.xml"}


class InvalidUpload(ValueError):
    """Carry a stable validation signal."""


def validate_payload(path: Path, content_type: str) -> None:
    """Inspect the staged file before accepting an upload.

    Check extension and MIME compatibility, format signatures, encryption, and
        structural readability. Invoke the relevant parser for formats
        requiring additional validation.

    Args:
            path: Staged file with its original format extension.
            content_type: Declared upload MIME type.

    Raises:
            InvalidUpload: If the format is unsupported, mismatched, empty,
            encrypted, or corrupt.
            OSError: If the initial file size lookup fails.
    """
    extension = path.suffix.lower()
    parser = get_parser(str(path))
    if parser is None or content_type not in MIME_TYPES.get(extension, set()):
        raise InvalidUpload(ResponseSignal.FILE_TYPE_MISMATCH.value)
    if not path.stat().st_size:
        raise InvalidUpload(ResponseSignal.FILE_EMPTY.value)
    try:
        with path.open("rb") as stream:
            signature = stream.read(8)
        if extension == ".pdf":
            if not signature.startswith(b"%PDF-"):
                raise InvalidUpload(ResponseSignal.FILE_TYPE_MISMATCH.value)
            with _pdf_lock, pymupdf.open(stream=path.read_bytes(), filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise InvalidUpload(ResponseSignal.FILE_PASSWORD_PROTECTED.value)
                if pdf.is_repaired or not len(pdf):
                    raise InvalidUpload(ResponseSignal.FILE_CORRUPTED.value)
                for page in pdf:
                    page.get_text()
            return
        if extension in IMAGE_FORMATS:
            with Image.open(path) as image:
                if image.format != IMAGE_FORMATS[extension]:
                    raise InvalidUpload(ResponseSignal.FILE_TYPE_MISMATCH.value)
                image.verify()
            with Image.open(path) as image:
                for index in range(image.n_frames):
                    image.seek(index)
                    image.load()
            return
        if extension in OFFICE_PARTS:
            if olefile.isOleFile(str(path)):
                with olefile.OleFileIO(str(path)) as ole:
                    if ole.exists("EncryptedPackage"):
                        raise InvalidUpload(ResponseSignal.FILE_PASSWORD_PROTECTED.value)
            with ZipFile(path) as archive:
                if OFFICE_PARTS[extension] not in archive.namelist():
                    raise InvalidUpload(ResponseSignal.FILE_TYPE_MISMATCH.value)
                if any(info.flag_bits & 1 for info in archive.infolist()):
                    raise InvalidUpload(ResponseSignal.FILE_PASSWORD_PROTECTED.value)
                if archive.testzip() is not None:
                    raise InvalidUpload(ResponseSignal.FILE_CORRUPTED.value)
        elif extension in {".xls", ".msg"}:
            if not olefile.isOleFile(str(path)):
                raise InvalidUpload(ResponseSignal.FILE_TYPE_MISMATCH.value)
        elif extension == ".eml":
            with path.open("rb") as stream:
                message = BytesParser(policy=policy.default).parse(stream)
            if not list(message.keys()) or message.defects:
                raise InvalidUpload(ResponseSignal.FILE_CORRUPTED.value)
        else:
            text = path.read_text(encoding="utf-8-sig")
            if "\x00" in text or not text.strip():
                raise InvalidUpload(ResponseSignal.FILE_CORRUPTED.value if text.strip() else ResponseSignal.FILE_EMPTY.value)
        parser.load()
    except InvalidUpload:
        raise
    except Exception as error:
        if "encrypt" in str(error).lower() or "password" in str(error).lower():
            raise InvalidUpload(ResponseSignal.FILE_PASSWORD_PROTECTED.value) from None
        raise InvalidUpload(ResponseSignal.FILE_CORRUPTED.value) from None
