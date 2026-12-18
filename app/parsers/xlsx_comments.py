"""Read cell comments with worksheet and cell anchors; never evaluate formulas."""
from __future__ import annotations

import posixpath
from io import BytesIO
from zipfile import ZipFile

from lxml import etree
from openpyxl.utils.cell import coordinate_to_tuple

from app.domain.models import SpreadsheetRow
from app.parsers.xlsx_stream import MAX_METADATA_BYTES, MAX_TEXT_CHARS, NS, REL


def append_comments(content: bytes, rows: list[SpreadsheetRow]) -> int:
    lookup = {(row.sheet_name, row.row_number): row for row in rows}
    count = chars = 0
    with ZipFile(BytesIO(content)) as archive:
        names = set(archive.namelist())

        def xml(name: str):  # type: ignore[no-untyped-def]
            if archive.getinfo(name).file_size > MAX_METADATA_BYTES:
                raise ValueError("Excel comment metadata exceeds limit")
            return etree.fromstring(archive.read(name), etree.XMLParser(resolve_entities=False, no_network=True))

        def relationships(part: str) -> dict[str, tuple[str, str]]:
            path = posixpath.join(posixpath.dirname(part), "_rels", posixpath.basename(part) + ".rels")
            if path not in names:
                return {}
            result = {}
            for rel in xml(path):
                if rel.get("TargetMode") == "External":
                    continue
                target = str(rel.get("Target", ""))
                target = posixpath.normpath(target.lstrip("/") if target.startswith("/") else posixpath.join(posixpath.dirname(part), target))
                if target in names and target.startswith("xl/"):
                    result[str(rel.get("Id"))] = (target, str(rel.get("Type", "")))
            return result

        sheets = relationships("xl/workbook.xml")
        for sheet in xml("xl/workbook.xml").findall(NS + "sheets/" + NS + "sheet"):
            title = str(sheet.get("name"))
            part = sheets[str(sheet.get(REL + "id"))][0]
            for target, kind in relationships(part).values():
                if not kind.endswith("/comments"):
                    continue
                for comment in xml(target).findall(NS + "commentList/" + NS + "comment"):
                    cell = str(comment.get("ref", ""))
                    number, _ = coordinate_to_tuple(cell)
                    value = "".join(comment.itertext()).strip()
                    if not value:
                        continue
                    chars += len(value)
                    count += 1
                    if chars > MAX_TEXT_CHARS or count > 100_000:
                        raise ValueError("Excel comments exceed text/count limit")
                    row = lookup.get((title, number))
                    if row is None:
                        row = SpreadsheetRow(sheet_name=title, row_number=number, column_headers=[], values=[])
                        rows.append(row)
                        lookup[(title, number)] = row
                    width = max(len(row.column_headers), len(row.values))
                    row.column_headers = [*row.column_headers, *[""] * (width - len(row.column_headers)), f"Comment {cell}"]
                    row.values = [*row.values, *[""] * (width - len(row.values)), value]
    return count
