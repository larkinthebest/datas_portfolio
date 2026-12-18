"""Bounded reader for legacy BIFF Excel workbooks, including generic Drive MIME."""
from __future__ import annotations

from collections.abc import Iterator
from time import monotonic
from typing import Any

import xlrd

from app.domain.models import SpreadsheetRow
from app.parsers.spreadsheet import SpreadsheetParser

OLE_SIGNATURE = bytes.fromhex("d0cf11e0a1b11ae1")


class LegacySpreadsheetParser(SpreadsheetParser):
    version = "legacy_spreadsheet_parser:v1"
    supported_mime_types = frozenset({"application/vnd.ms-excel"})

    @staticmethod
    def _extract(content: bytes) -> tuple[list[SpreadsheetRow], list[str]]:
        rows, warnings = SpreadsheetParser._extract_iter(iter_xls_rows(content))
        warnings.append("Legacy XLS: formula results use saved Excel values; formulas are not recalculated")
        return rows, warnings


def iter_xls_rows(content: bytes) -> Iterator[tuple[str, int, list[Any], list[int]]]:
    if not content.startswith(OLE_SIGNATURE):
        raise ValueError("Legacy Excel file does not have an OLE signature")
    if len(content) > 20 * 1024 * 1024:
        raise ValueError("Legacy XLS exceeds 20 MiB input limit")
    book = xlrd.open_workbook(file_contents=content, on_demand=True, ragged_rows=True)
    started = monotonic()
    count = 0
    populated = 0
    try:
        if book.nsheets > 256:
            raise ValueError("Legacy XLS exceeds 256 sheet limit")
        for index in range(book.nsheets):
            sheet = book.sheet_by_index(index)
            try:
                for row_index in range(sheet.nrows):
                    if monotonic() - started > 120:
                        raise ValueError("Legacy XLS extraction exceeds 120 seconds")
                    cells = sheet.row(row_index)
                    count += len(cells)
                    if count > 2_000_000:
                        raise ValueError("Legacy XLS exceeds 2 million cell limit")
                    values = [_cell_value(cell, book.datemode) for cell in cells]
                    if any(value is not None and value != "" for value in values):
                        populated += 1
                        if populated > 100_000:
                            raise ValueError("Legacy XLS exceeds 100000 populated row limit")
                        yield sheet.name, row_index + 1, values, []
            finally:
                book.unload_sheet(index)
    finally:
        book.release_resources()


def _cell_value(cell: Any, datemode: int) -> Any:
    if cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
        return None
    if cell.ctype == xlrd.XL_CELL_DATE:
        try:
            return xlrd.xldate_as_datetime(cell.value, datemode).isoformat(sep=" ")
        except (ValueError, OverflowError):
            return f"{cell.value} [invalid Excel date; original numeric value retained]"
    if cell.ctype == xlrd.XL_CELL_BOOLEAN:
        return bool(cell.value)
    if cell.ctype == xlrd.XL_CELL_ERROR:
        return xlrd.error_text_from_code.get(cell.value, f"Excel error {cell.value}")
    if cell.ctype == xlrd.XL_CELL_NUMBER and float(cell.value).is_integer():
        return int(cell.value)
    return cell.value
