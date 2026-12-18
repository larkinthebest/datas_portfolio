from __future__ import annotations

import csv
import io

from app.domain.german import normalize_german_text
from app.domain.models import ParsedDocument, ParsedPage, ProcessingStatus, SpreadsheetRow


class TextParser:
    version = "text_parser:v2"
    supported_mime_types = frozenset({"text/plain", "text/markdown", "text/csv", "application/csv"})

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        warnings: list[str] = []
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("cp1252", errors="strict")
            warnings.append("Decoded as Windows-1252; verify encoding before relying on extracted text")
        if file_name.lower().endswith(".csv"):
            try:
                # German decimal commas must not win a tie with real semicolon delimiters.
                dialect = csv.Sniffer().sniff(text[:8192], delimiters=";\t|")
            except csv.Error:
                try:
                    dialect = csv.Sniffer().sniff(text[:8192], delimiters=",")
                except csv.Error:
                    dialect = csv.excel
            reader = csv.reader(io.StringIO(text), dialect=dialect)
            headers = next(reader, [])
            if len(headers) > 500:
                raise ValueError("CSV exceeds column limit")
            rows = [SpreadsheetRow(sheet_name=file_name, row_number=1,
                column_headers=headers, values=headers)] if headers else []
            warnings.append("CSV column labels inferred from first row; first row retained as evidence")
            for index, values in enumerate(reader, start=2):
                if index > 100_000 or len(values) > 500:
                    raise ValueError("CSV exceeds row/column limits")
                if any(values):
                    rows.append(SpreadsheetRow(sheet_name=file_name, row_number=index,
                                               column_headers=headers, values=values))
            return ParsedDocument(rows=rows, original_text=text, normalized_text=normalize_german_text(text),
                status=ProcessingStatus.READY if rows else ProcessingStatus.FAILED,
                parser_version=self.version, warnings=warnings)

        normalized = normalize_german_text(text)
        return ParsedDocument(
            pages=[
                ParsedPage(
                    page_number=1,
                    text=text,
                    char_count=len(text.strip()),
                    has_text_layer=True,
                )
            ],
            original_text=text,
            normalized_text=normalized,
            status=ProcessingStatus.READY if normalized else ProcessingStatus.FAILED,
            parser_version=self.version, warnings=warnings,
        )
