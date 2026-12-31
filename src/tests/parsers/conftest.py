import json
from email import policy
from email.message import EmailMessage
from struct import pack

import openpyxl
import pymupdf
import pytest
import xlwt
from docx import Document as WordDocument
from extract_msg.ole_writer import OleWriter
from fastapi.testclient import TestClient
from openpyxl.worksheet.formula import ArrayFormula
from pptx import Presentation
from pptx.util import Inches

from controllers.ProjectController import ProjectController
from helpers.config import Settings
from main import app

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
SUPPORTED_MIME_TYPES = (
    "application/json",
    "application/pdf",
    "application/vnd.ms-excel",
    "application/vnd.ms-outlook",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/xml",
    "message/rfc822",
    "text/csv",
    "text/html",
    "text/markdown",
    "text/plain",
    XLSX_MIME,
)


@pytest.fixture
def api_client(monkeypatch, tmp_path):
    """Provide an API client with a temporary project and controlled settings.

    Args:
        monkeypatch: Fixture used to override environment settings and the project
            resolver.
        tmp_path: Temporary parent directory for project storage.

    Yields:
        A TestClient while the FastAPI lifespan is active.
    """
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.delenv("DOCNEXUS_DATABASE_URL", raising=False)
    monkeypatch.setenv("APP_NAME", "DocNexus")
    monkeypatch.setenv("APP_VERSION", "1.0")
    monkeypatch.setenv("FILE_ALLOWED_TYPES", json.dumps(SUPPORTED_MIME_TYPES))
    monkeypatch.setenv("FILE_MAX_SIZE", "10")
    monkeypatch.setenv("FILE_DEFAULT_CHUNK_SIZE", "1024")
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(ProjectController, "get_project_path", lambda *_args, **_kwargs: str(project))
    with TestClient(app) as client:
        yield client


@pytest.fixture
def xlsx_file(tmp_path):
    """Create a workbook with formulas, a merged range, and a hidden worksheet.

    Args:
        tmp_path: Temporary directory for the workbook.

    Returns:
        The path to the generated XLSX file.
    """
    path = tmp_path / "invoice.XLSX"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Quantity", "Price", "Total"])
    sheet.append([5, 200, "=A2*B2"])
    sheet["D2"] = ArrayFormula("D2:D2", "=SUM(A2:B2)")
    sheet.merge_cells("A3:B3")
    workbook.create_sheet("Hidden").sheet_state = "veryHidden"
    workbook.save(path)
    return path


@pytest.fixture
def xls_file(tmp_path):
    """Create a legacy workbook with a zero-padded string and a number.

    Args:
        tmp_path: Temporary directory for the workbook.

    Returns:
        The path to the generated XLS file.
    """
    path = tmp_path / "legacy.xls"
    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("Legacy")
    sheet.write(0, 0, "000125")
    sheet.write(0, 1, 2)
    workbook.save(str(path))
    return path


@pytest.fixture
def pdf_file(tmp_path):
    """Create a one-page PDF with a native text layer.

    Args:
        tmp_path: Temporary directory for the PDF.

    Returns:
        The path to the generated PDF.
    """
    path = tmp_path / "invoice.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Invoice PDF")
        pdf.save(path)
    return path


@pytest.fixture
def docx_file(tmp_path):
    """Create a Word file containing a single paragraph.

    Args:
        tmp_path: Temporary directory for the Word file.

    Returns:
        The path to the generated DOCX file.
    """
    path = tmp_path / "paragraph.docx"
    word = WordDocument()
    word.add_paragraph("Word paragraph")
    word.save(path)
    return path


@pytest.fixture
def pptx_file(tmp_path):
    """Create a slide containing grouped text and a table.

    Args:
        tmp_path: Temporary directory for the presentation.

    Returns:
        The path to the generated PPTX file.
    """
    path = tmp_path / "invoice.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(Inches(0), Inches(0), Inches(2), Inches(1)).text = "Grouped title"
    table = slide.shapes.add_table(1, 2, Inches(0), Inches(1), Inches(3), Inches(1)).table
    table.cell(0, 0).text = "Quantity"
    table.cell(0, 1).text = "2"
    presentation.save(path)
    return path


@pytest.fixture
def eml_file(tmp_path, pdf_file, xlsx_file):
    """Create an EML message containing valid, invalid, and nested attachments.

    Args:
        tmp_path: Temporary directory for the message.
        pdf_file: PDF fixture attached to the root message.
        xlsx_file: Workbook fixture attached to the root message.

    Returns:
        The path to the serialized email.
    """
    message = EmailMessage()
    message["Subject"] = "Invoice"
    message["From"] = "sender@example.invalid"
    message["To"] = "recipient@example.invalid"
    message["Message-ID"] = "<invoice@example.invalid>"
    message.set_content("Main body")
    message.add_alternative("<p>Alternate body</p>", subtype="html")
    message.add_attachment(pdf_file.read_bytes(), "application", "pdf", filename="invoice.pdf")
    message.add_attachment(
        xlsx_file.read_bytes(), *XLSX_MIME.split("/"), filename="invoice.xlsx"
    )
    message.add_attachment(b"ID\n99", "application", "octet-stream", filename="rejected.csv")
    message.add_attachment(b"invalid", *XLSX_MIME.split("/"), filename="broken.xlsx")

    child = EmailMessage()
    child["Subject"] = "Forwarded"
    child.set_content("<strong>HTML body</strong><noscript>ignore me</noscript>", subtype="html")
    child.add_attachment(b"ID\n000123", "text", "csv", filename="child.csv")
    message.add_attachment(child, filename="forwarded.eml")

    path = tmp_path / "invoice.eml"
    path.write_bytes(message.as_bytes(policy=policy.SMTP))
    return path


@pytest.fixture
def msg_file(tmp_path):
    """Create a Unicode Outlook message with by-value and embedded attachments.

    Args:
        tmp_path: Temporary directory for the message.

    Returns:
        The path to the generated MSG file.
    """
    path = tmp_path / "invoice.msg"
    writer = OleWriter()

    def add_string(stream, value):
        """Write a UTF-16LE string stream for the Outlook fixture.

        Args:
            stream: Stream name or nested storage path understood by the OLE writer.
            value: Text to encode and store in the stream.
        """
        writer.addEntry(stream, value.encode("utf-16-le"))

    # Write a Unicode Outlook message with both by-value and embedded attachments.
    unicode_flag = pack("<IIII", 0x340D0003, 0, 0x00040000, 0)
    message_header = pack("<8xIIII8x", 0, 2, 0, 2)
    writer.addEntry("__properties_version1.0", message_header + unicode_flag)
    named_storage = "__nameid_version1.0"
    writer.addEntry(named_storage, storage=True)
    for stream in ("00020102", "00030102", "00040102"):
        writer.addEntry([named_storage, f"__substg1.0_{stream}"], b"")
    add_string("__substg1.0_001A001F", "IPM.Note")
    add_string("__substg1.0_0037001F", "Outlook invoice")
    add_string("__substg1.0_1000001F", "Outlook body")
    add_string("__substg1.0_007D001F", "From: sender@example.invalid\r\nTo: recipient@example.invalid\r\n")

    storage = "__attach_version1.0_#00000000"
    writer.addEntry(storage, storage=True)
    by_value_method = pack("<8xIIII", 0x37050003, 0, 1, 0)
    writer.addEntry([storage, "__properties_version1.0"], by_value_method)
    writer.addEntry([storage, "__substg1.0_37010102"], b"ID\n000124")
    add_string([storage, "__substg1.0_3707001F"], "invoice.csv")
    add_string([storage, "__substg1.0_370E001F"], "text/csv")

    storage = "__attach_version1.0_#00000001"
    writer.addEntry(storage, storage=True)
    embedded_method = pack("<8xIIII", 0x37050003, 0, 5, 0)
    writer.addEntry([storage, "__properties_version1.0"], embedded_method)
    add_string([storage, "__substg1.0_3707001F"], "forwarded.msg")
    embedded = [storage, "__substg1.0_3701000D"]
    writer.addEntry(embedded, storage=True)
    writer.addEntry([*embedded, "__properties_version1.0"], bytes(24) + unicode_flag)
    add_string([*embedded, "__substg1.0_001A001F"], "IPM.Note")
    add_string([*embedded, "__substg1.0_0037001F"], "Forwarded Outlook invoice")
    add_string([*embedded, "__substg1.0_1000001F"], "Forwarded Outlook body")

    writer.write(path)
    return path
