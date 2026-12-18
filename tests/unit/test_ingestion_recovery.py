from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import xlrd
from docx import Document

from app.domain.models import ParsedDocument, ParsedPage, SpreadsheetRow
from app.parsers.extra import BinaryTextParser, LegacyWordParser, VideoFileParser
from app.parsers.sanitize import sanitize_extracted_text
from app.parsers.xls import LegacySpreadsheetParser, _cell_value


async def test_docx_with_legacy_extension_keeps_text_and_tables():
    doc = Document()
    doc.add_paragraph("Miete 123,45 EUR; Приложение")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Nebenkosten 40 EUR"
    output = BytesIO()
    doc.save(output)
    parsed = await LegacyWordParser().parse(output.getvalue(), file_name="wrong.doc")
    assert "123,45" in parsed.original_text and "Приложение" in parsed.original_text
    assert "Nebenkosten 40 EUR" in parsed.original_text
    assert any("internally DOCX" in warning for warning in parsed.warnings)


async def test_legacy_xls_and_generic_mime_keep_sheet_row_and_values():
    content = (Path(__file__).parents[1] / "fixtures" / "legacy-recovery.xls").read_bytes()
    for parser in (LegacySpreadsheetParser(), BinaryTextParser()):
        parsed = await parser.parse(content, file_name="wrong.extension")
        assert parsed.status == "ready"
        assert [row.row_number for row in parsed.rows] == [1, 4, 1]
        assert parsed.rows[1].sheet_name == "Finance"
        assert parsed.rows[1].values == ["Loan 000123", "1234.5", "False"]
        assert parsed.rows[2].sheet_name == "Другой лист"
        assert "2020-02-04" in parsed.rows[2].values[0]


def test_xls_error_and_invalid_dates_are_not_discarded():
    assert _cell_value(SimpleNamespace(ctype=xlrd.XL_CELL_ERROR, value=7), 0) == "#DIV/0!"
    assert "6692259" in _cell_value(SimpleNamespace(ctype=xlrd.XL_CELL_DATE, value=6692259), 0)
    assert _cell_value(SimpleNamespace(ctype=xlrd.XL_CELL_NUMBER, value=1234.0), 0) == 1234


async def test_xls_rejects_wrong_signature_and_oversized_input():
    with pytest.raises(ValueError, match="OLE signature"):
        await LegacySpreadsheetParser().parse(b"plain text", file_name="fake.xls")
    from app.parsers.xls import OLE_SIGNATURE
    with pytest.raises(ValueError, match="20 MiB"):
        await LegacySpreadsheetParser().parse(OLE_SIGNATURE + b" " * (20 * 1024 * 1024), file_name="huge.xls")


def test_nul_replacement_covers_pages_tables_rows_and_warns_without_mutating_input():
    document = ParsedDocument(parser_version="test", original_text="12\x0034",
        normalized_text="12\x0034", warnings=["bad\x00glyph"],
        pages=[ParsedPage(page_number=1, text="12\x0034", char_count=5, has_text_layer=True,
                          tables=[[["a\x00b"]]])],
        rows=[SpreadsheetRow(sheet_name="sheet\x00", row_number=7,
                             column_headers=["header\x00"], values=["value\x00"])])
    cleaned = sanitize_extracted_text(document)
    assert cleaned.original_text == "12�34"
    assert "\\u0000" not in cleaned.model_dump_json()
    assert cleaned.pages[0].tables == [[["a�b"]]]
    assert any("NUL" in warning for warning in cleaned.warnings)
    assert document.original_text == "12\x0034"
    assert sanitize_extracted_text(cleaned) is cleaned


async def test_video_is_explicitly_skipped_not_reported_as_recognized():
    parsed = await VideoFileParser().parse(b"", file_name="IMG.mov")
    assert parsed.status == "skipped" and not parsed.pages
    assert "Video is not supported" in parsed.warnings[0]


def test_wide_colored_screenshot_has_bounded_threshold_fallback(monkeypatch):
    from PIL import Image

    from app.integrations.ocr import TesseractOCRProvider

    seen = []

    def recognize(image, **kwargs):
        seen.append((image.size, kwargs.get("config"), image.getpixel((0, 0))))
        return "36190N 19.02.2018" if len(seen) == 3 else ""

    monkeypatch.setattr("pytesseract.image_to_string", recognize)
    with Image.new("RGB", (1000, 100), (147, 197, 197)) as image:
        result = TesseractOCRProvider(max_image_pixels=200000)._recognize(image)
    assert result == "36190N 19.02.2018"
    assert len(seen) == 3 and seen[-1][1:] == ("--psm 6", 255)
    assert seen[-1][0][0] * seen[-1][0][1] <= 200000
