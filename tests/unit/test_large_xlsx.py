from datetime import datetime
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from openpyxl import Workbook
from openpyxl.styles import PatternFill
from openpyxl.utils.datetime import CALENDAR_MAC_1904

from app.parsers import xlsx_stream
from app.parsers.spreadsheet import SpreadsheetParser


def workbook_bytes(workbook):
    out = BytesIO()
    workbook.save(out)
    workbook.close()
    return out.getvalue()


def replace_part(content, name, replacement):
    out = BytesIO()
    with ZipFile(BytesIO(content)) as source, ZipFile(out, "w", ZIP_DEFLATED) as target:
        for item in source.infolist():
            target.writestr(item.filename, replacement if item.filename == name else source.read(item.filename))
    return out.getvalue()


async def test_sparse_extreme_dimensions_keep_only_data_and_original_coordinates():
    book = Workbook()
    sheet = book.active
    sheet.title = "Costs"
    sheet.append(["Description", "Amount"])
    sheet["B500000"] = 123.45
    sheet["XFD1048576"].fill = PatternFill(fill_type="solid", fgColor="FF0000")
    parsed = await SpreadsheetParser().parse(workbook_bytes(book), file_name="sparse.xlsx")
    assert [(r.row_number, r.values) for r in parsed.rows] == [
        (1, ["Description", "Amount"]), (500000, ["", "123.45"])]
    assert parsed.rows[1].sheet_name == "Costs"
    assert parsed.rows[1].column_headers == ["Description", "Amount"]


@pytest.mark.parametrize("mac_epoch", [False, True])
async def test_dates_booleans_zero_and_inline_unicode_survive(mac_epoch):
    book = Workbook()
    if mac_epoch:
        book.epoch = CALENDAR_MAC_1904
    book.active.append(["Name", "Date", "Paid", "Balance"])
    book.active.append(["Müller / арендатор", datetime(2020, 2, 29), False, 0])
    parsed = await SpreadsheetParser().parse(workbook_bytes(book), file_name="dates.xlsx")
    assert parsed.rows[1].values == ["Müller / арендатор", "2020-02-29 00:00:00", "False", "0"]


async def test_cached_and_missing_formulas_shared_strings_and_late_columns():
    book = Workbook()
    content = workbook_bytes(book)
    ns = xlsx_stream.NS[1:-1]
    xml = f'''<worksheet xmlns="{ns}"><dimension ref="A1:A1"/><sheetData>
    <row r="3"><c r="A3" t="inlineStr"><is><r><t>Name</t></r></is></c><c r="B3" t="inlineStr"><is><t>Amount</t></is></c></row>
    <row r="9"><c r="A9" t="s"><v>0</v></c><c r="B9"><f>1+2</f><v>3</v></c><c r="D9"><f>SUM(B9)</f><v/></c></row>
    </sheetData></worksheet>'''
    content = replace_part(content, "xl/worksheets/sheet1.xml", xml)
    out = BytesIO(content)
    with ZipFile(out, "a", ZIP_DEFLATED) as archive:
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}"><si><r><t>Rent </t></r><r><t>2020</t></r></si></sst>')
    parsed = await SpreadsheetParser().parse(out.getvalue(), file_name="formulas.xlsx")
    assert parsed.rows[1].row_number == 9
    assert parsed.rows[1].values == ["Rent 2020", "3", "", "[formula result unavailable]"]
    assert "Column 4: [formula result unavailable]" in parsed.original_text
    assert any("row 9, column 4" in w for w in parsed.warnings)


async def test_large_blank_xml_is_streamed_but_data_budget_is_enforced(monkeypatch):
    book = Workbook()
    book.active.append(["Name", "Amount"])
    content = workbook_bytes(book)
    with ZipFile(BytesIO(content)) as archive:
        xml = archive.read("xl/worksheets/sheet1.xml")
    padding = b'<row r="2">' + b'<c s="0"/>' * 600 + b'</row>'
    content = replace_part(content, "xl/worksheets/sheet1.xml", xml.replace(b'</sheetData>', padding + b'</sheetData>'))
    monkeypatch.setattr(xlsx_stream, "MAX_CELLS", 2)
    rows = SpreadsheetParser._extract_rows(content)
    assert len(rows) == 1
    monkeypatch.setattr(xlsx_stream, "MAX_CELLS", 1)
    with pytest.raises(ValueError, match="memory limit"):
        SpreadsheetParser._extract_rows(content)


def test_expanded_archive_limit_remains_enforced(monkeypatch):
    book = Workbook()
    content = workbook_bytes(book)
    monkeypatch.setattr(xlsx_stream, "MAX_EXPANDED_BYTES", 1)
    with pytest.raises(ValueError, match="expanded size"):
        SpreadsheetParser._extract_rows(content)


def test_worksheet_dtd_is_rejected():
    content = workbook_bytes(Workbook())
    replacement = f'<!DOCTYPE worksheet [<!ENTITY sample "bad">]><worksheet xmlns="{xlsx_stream.NS[1:-1]}"><sheetData/></worksheet>'
    content = replace_part(content, "xl/worksheets/sheet1.xml", replacement)
    with pytest.raises(ValueError, match="DTD"):
        SpreadsheetParser._extract_rows(content)
