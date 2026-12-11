import pytest
from defusedxml.common import DTDForbidden

from services.document_processing.ParserFactory import get_parser


def test_xlsx_preserves_cell_metadata(xlsx_file):
    sheet, hidden = get_parser(str(xlsx_file)).load()
    assert sheet.metadata["rows"][1][2] == {
        "coordinate": "C2", "value": "=A2*B2", "data_type": "f"
    }
    assert sheet.metadata["rows"][1][3]["value"] == "=SUM(A2:B2)"
    assert sheet.metadata["merged_cells"] == ["A3:B3"]
    assert hidden.metadata["sheet_state"] == "veryHidden"


def test_xls_preserves_string_identifiers(xls_file):
    sheet, = get_parser(str(xls_file)).load()
    assert sheet.metadata["sheet_name"] == "Legacy"
    assert sheet.metadata["rows"] == [["000125", 2.0]]


def test_csv_preserves_quoted_fields_and_leading_zeroes(tmp_path):
    path = tmp_path / "invoice.csv"
    path.write_bytes(b'\xef\xbb\xbfID,Note\r\n000125,"one, two"\r\n000126,"line one\r\nline two"\r\n')
    document, = get_parser(str(path)).load()
    assert document.metadata["rows"] == [
        ["ID", "Note"], ["000125", "one, two"], ["000126", "line one\r\nline two"],
    ]
    assert document.metadata["row_count"] == 3


@pytest.mark.parametrize("extension", ["txt", "md"])
def test_text_and_markdown_read_utf8_bom(tmp_path, extension):
    path = tmp_path / f"invoice.{extension}"
    path.write_text("# Invoice\nTotal", encoding="utf-8-sig")
    document, = get_parser(str(path)).load()
    assert document.page_content == "# Invoice\nTotal"
    assert document.metadata["line_count"] == 2
    assert document.metadata["character_count"] == len(document.page_content)
    assert document.metadata["format"] == extension


def test_json_preserves_nested_data_and_unicode(tmp_path):
    path = tmp_path / "invoice.json"
    path.write_text('{"invoice": {"id": "INV-1052", "currency": "\u20ac"}}', encoding="utf-8-sig")
    document, = get_parser(str(path)).load()
    assert document.metadata["structured_data"] == {"invoice": {"id": "INV-1052", "currency": "€"}}
    assert document.metadata["structure_type"] == "dict"
    assert "€" in document.page_content


def test_xml_exposes_root_and_attributes(tmp_path):
    path = tmp_path / "invoice.xml"
    path.write_text('<invoice id="INV-1052"><total>2500</total></invoice>', encoding="utf-8")
    document, = get_parser(str(path)).load()
    assert document.metadata["root_tag"] == "invoice"
    assert document.metadata["attributes"] == {"id": "INV-1052"}
    assert "<total>2500</total>" in document.page_content


def test_xml_rejects_dtd(tmp_path):
    path = tmp_path / "invalid.xml"
    path.write_text('<!DOCTYPE invoice><invoice/>', encoding="utf-8")
    with pytest.raises(DTDForbidden):
        get_parser(str(path)).load()


@pytest.mark.parametrize("extension", ["html", "htm"])
def test_html_extracts_structure_and_visible_text(tmp_path, extension):
    path = tmp_path / f"invoice.{extension}"
    path.write_text(
        "<title>Invoice</title><h2>Payment <em>history</em></h2>"
        "<table><tr><th>ID</th></tr><tr><td>125</td></tr></table>"
        '<a href="https://example.invalid/order">Order</a><script>hidden</script>'
        "<style>hidden</style><noscript>hidden</noscript>",
        encoding="utf-8",
    )
    document, = get_parser(str(path)).load()
    assert document.metadata["title"] == "Invoice"
    assert document.metadata["headings"] == [{"level": "h2", "text": "Payment history"}]
    assert document.metadata["tables"] == [[["ID"], ["125"]]]
    assert document.metadata["links"] == [{"href": "https://example.invalid/order", "text": "Order"}]
    assert "hidden" not in document.page_content


def test_powerpoint_extracts_grouped_text_and_tables(pptx_file):
    document, = get_parser(str(pptx_file)).load()
    assert document.metadata["slide_number"] == 1
    assert document.metadata["tables"] == [[["Quantity", "2"]]]
    assert "Grouped title" in document.page_content
    assert "Quantity | 2" in document.page_content


def test_eml_prefers_plain_text_and_lists_attachments(eml_file):
    email, = get_parser(str(eml_file)).load()
    assert email.page_content.strip() == "Main body"
    assert email.metadata["message_id"] == "<invoice@example.invalid>"
    assert email.metadata["body_content_type"] == "text/plain"
    assert [item["filename"] for item in email.metadata["attachments"]] == [
        "invoice.pdf", "invoice.xlsx", "rejected.csv", "broken.xlsx", "forwarded.eml",
    ]


def test_msg_reads_outlook_body_and_attachment_metadata(msg_file):
    email, = get_parser(str(msg_file)).load()
    assert email.page_content == "Outlook body"
    assert email.metadata["subject"] == "Outlook invoice"
    assert email.metadata["attachments"] == [
        {"filename": "invoice.csv", "content_type": "text/csv"},
        {"filename": "forwarded.msg", "content_type": "application/vnd.ms-outlook"},
    ]
