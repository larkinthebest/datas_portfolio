from __future__ import annotations

import asyncio
from collections.abc import Iterable
from itertools import zip_longest
from typing import Any

from app.domain.german import normalize_german_text
from app.domain.models import ParsedDocument, ProcessingStatus, SpreadsheetRow
from app.parsers.xlsx_comments import append_comments
from app.parsers.xlsx_stream import MAX_TEXT_CHARS, iter_xlsx_rows


class SpreadsheetParser:
    version = "spreadsheet_parser:v4"
    supported_mime_types = frozenset({"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"})

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        return await asyncio.to_thread(self._parse, content)

    def _parse(self, content: bytes) -> ParsedDocument:
        rows, warnings = self._extract(content)
        count = append_comments(content, rows) if content.startswith(b"PK") else 0
        if count:
            warnings.append(f"Included {count} Excel comments with cell anchors")
        if not rows:
            warnings.append("Workbook has no populated cells; nothing to index")
        rendered = "\n\n".join(self.render_row(row) for row in rows)
        if len(rendered) > MAX_TEXT_CHARS:
            raise ValueError("XLSX text including comments exceeds memory limit")
        return ParsedDocument(rows=rows, original_text=rendered,
            normalized_text=normalize_german_text(rendered), warnings=warnings,
            status=ProcessingStatus.READY if rows else ProcessingStatus.SKIPPED, parser_version=self.version)

    @staticmethod
    def _extract(content: bytes) -> tuple[list[SpreadsheetRow], list[str]]:
        return SpreadsheetParser._extract_iter(iter_xlsx_rows(content))

    @staticmethod
    def _extract_iter(records: Iterable[tuple[str, int, list[Any], list[int]]]) -> tuple[list[SpreadsheetRow], list[str]]:
        result: list[SpreadsheetRow] = []
        warnings: list[str] = []
        headers: list[str] | None = None
        previous_sheet: str | None = None
        retained_chars = 0
        for title, number, row, uncached in records:
            if title != previous_sheet:
                headers = None
                previous_sheet = title
            for column in uncached:
                if len(warnings) < 100:
                    warnings.append(f"Uncached formula: {title}, row {number}, column {column}")
            rendered = [str(value) if value is not None else "" for value in row]
            if headers is None:
                nonempty = [v for v in row if v is not None and v != ""]
                if not uncached and len(nonempty) >= 2 and all(isinstance(v, str) and not v.startswith("=") for v in nonempty):
                    headers = [str(v) if v is not None else "" for v in row]
                    if len(warnings) < 100:
                        warnings.append(f"Column labels inferred in {title}; first row also retained as evidence")
                else:
                    headers = [f"Column {i+1}" for i in range(len(row))]
                    if len(warnings) < 100:
                        warnings.append(f"No unambiguous header detected in {title}; all rows retained")
            parsed_row = SpreadsheetRow(sheet_name=title, row_number=number,
                column_headers=headers, values=rendered)
            retained_chars += len(SpreadsheetParser.render_row(parsed_row))
            if retained_chars > MAX_TEXT_CHARS:
                raise ValueError("XLSX rendered text exceeds memory limit")
            result.append(parsed_row)
        return result, warnings

    @staticmethod
    def _extract_rows(content: bytes) -> list[SpreadsheetRow]:
        return SpreadsheetParser._extract(content)[0]

    @staticmethod
    def render_row(row: SpreadsheetRow) -> str:
        fields = [f"{header or f'Column {index+1}'}: {value}"
            for index, (header, value) in enumerate(zip_longest(row.column_headers, row.values, fillvalue="")) if value]
        return f"Sheet: {row.sheet_name}\nRow: {row.row_number}\n" + "\n".join(fields)
