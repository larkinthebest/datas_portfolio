"""Read sparse worksheet XML once without materialising styled empty rectangles."""
from __future__ import annotations

import math
import posixpath
from collections.abc import Iterator
from io import BytesIO
from time import monotonic
from typing import Any
from zipfile import ZipFile

from lxml import etree
from openpyxl.styles.numbers import BUILTIN_FORMATS, is_date_format, is_timedelta_format
from openpyxl.utils.cell import coordinate_to_tuple
from openpyxl.utils.datetime import (
    CALENDAR_MAC_1904,
    CALENDAR_WINDOWS_1900,
    from_excel,
    from_ISO8601,
)

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
MAX_EXPANDED_BYTES = 1024 * 1024 * 1024
MAX_METADATA_BYTES = 32 * 1024 * 1024
MAX_TEXT_CHARS = 20_000_000
MAX_ROWS = 100_000
MAX_CELLS = 2_000_000
MAX_XML_CELLS = 25_000_000
MAX_SECONDS = 600


def _release(element: Any) -> None:
    element.clear()
    parent = element.getparent()
    if parent is not None:
        while element.getprevious() is not None:
            del parent[0]


def _rich_text(element: Any) -> str:
    return "".join(str(t.text or "") for t in element.iter(NS + "t")
                   if t.getparent().tag != NS + "rPh")


def iter_xlsx_rows(content: bytes) -> Iterator[tuple[str, int, list[object], list[int]]]:
    """Yield populated rows and columns with uncached formulas. Never evaluate formulas.

    ZIP/metadata, XML work, retained cells/text and elapsed time are bounded separately.
    Original coordinates are retained even when rows or columns are far apart.
    """
    started = monotonic()
    with ZipFile(BytesIO(content)) as archive:
        entries = archive.infolist()
        names = [item.filename for item in entries]
        if len(names) != len(set(names)) or len(entries) > 10_000:
            raise ValueError("XLSX has duplicate archive entries or exceeds entry limit")
        if sum(item.file_size for item in entries) > MAX_EXPANDED_BYTES:
            raise ValueError("XLSX exceeds streaming expanded size limit (1 GiB)")
        metadata_size = sum(item.file_size for item in entries
                            if not item.filename.startswith("xl/worksheets/"))
        if metadata_size > MAX_METADATA_BYTES:
            raise ValueError("XLSX metadata exceeds 32 MiB limit")

        def xml(name: str) -> Any:
            if archive.getinfo(name).file_size > MAX_METADATA_BYTES:
                raise ValueError("XLSX metadata part exceeds limit")
            root = etree.fromstring(archive.read(name), etree.XMLParser(
                resolve_entities=False, no_network=True, load_dtd=False))
            if root.getroottree().docinfo.doctype:
                raise ValueError("DTD is not allowed in XLSX XML")
            return root

        workbook = xml("xl/workbook.xml")
        relationships = xml("xl/_rels/workbook.xml.rels")
        targets: dict[str, str] = {}
        for relationship in relationships:
            if relationship.get("TargetMode") == "External":
                continue
            if not str(relationship.get("Type", "")).endswith("/worksheet"):
                continue
            target = str(relationship.get("Target", ""))
            target = posixpath.normpath(target.lstrip("/") if target.startswith("/")
                                       else posixpath.join("xl", target))
            if not target.startswith("xl/worksheets/") or target not in names:
                raise ValueError("Invalid XLSX worksheet relationship")
            targets[str(relationship.get("Id"))] = target

        shared: list[str] = []
        shared_chars = 0
        if "xl/sharedStrings.xml" in names:
            with archive.open("xl/sharedStrings.xml") as stream:
                for _, element in etree.iterparse(stream, events=("end",), tag=NS + "si",
                                                   resolve_entities=False, no_network=True):
                    if element.getroottree().docinfo.doctype:
                        raise ValueError("DTD is not allowed in XLSX XML")
                    shared_text = _rich_text(element)
                    shared_chars += len(shared_text)
                    if len(shared) >= MAX_CELLS or shared_chars > MAX_TEXT_CHARS:
                        raise ValueError("XLSX shared strings exceed memory limit")
                    shared.append(shared_text)
                    _release(element)

        formats: list[str] = []
        if "xl/styles.xml" in names:
            styles = xml("xl/styles.xml")
            custom = {int(f.get("numFmtId")): str(f.get("formatCode", ""))
                      for f in styles.findall(NS + "numFmts/" + NS + "numFmt")}
            formats = [custom.get(int(f.get("numFmtId", "0")),
                                  BUILTIN_FORMATS.get(int(f.get("numFmtId", "0")), ""))
                       for f in styles.findall(NS + "cellXfs/" + NS + "xf")]
        properties = workbook.find(NS + "workbookPr")
        epoch = CALENDAR_MAC_1904 if properties is not None and properties.get("date1904") in {"1", "true"} else CALENDAR_WINDOWS_1900

        def cell_value(cell: Any) -> object:
            kind = cell.get("t", "n")
            raw = cell.findtext(NS + "v")
            if cell.find(NS + "f") is not None and raw in {None, ""}:
                return "[formula result unavailable]"
            if kind == "inlineStr":
                return _rich_text(cell)
            if raw is None or raw == "":
                return None
            if kind == "s":
                index = int(raw)
                if not 0 <= index < len(shared):
                    raise ValueError("Invalid XLSX shared string reference")
                return shared[index]
            if kind == "b":
                return bool(int(raw))
            if kind == "d":
                return from_ISO8601(raw)  # type: ignore[no-untyped-call]
            if kind != "n":
                return str(raw)
            value = float(raw) if any(c in raw for c in ".Ee") else int(raw)
            if not math.isfinite(value):
                raise ValueError("Non-finite XLSX cell value")
            style = int(cell.get("s", "0"))
            number_format = formats[style] if 0 <= style < len(formats) else ""
            if is_date_format(number_format):
                try:
                    return from_excel(value, epoch, timedelta=is_timedelta_format(number_format))
                except (OverflowError, ValueError):
                    return f"{raw} [invalid Excel date; original numeric value retained]"
            return value

        xml_cells = populated_rows = allocated_cells = text_chars = 0
        for sheet in workbook.findall(NS + "sheets/" + NS + "sheet"):
            title = str(sheet.get("name", ""))
            sheet_target = targets.get(str(sheet.get(REL + "id")))
            if sheet_target is None:
                raise ValueError(f"Unsupported or missing worksheet relationship: {title}")
            values: dict[int, object] = {}
            uncached: list[int] = []
            row_number = previous_row = 0
            previous_column = 0
            previous_empty_reference: str | None = None
            in_cell = False
            events_seen = 0
            with archive.open(sheet_target) as stream:
                for event, element in etree.iterparse(stream, events=("start", "end"),
                        resolve_entities=False, no_network=True):
                    events_seen += 1
                    if events_seen % 4096 == 0 and monotonic() - started > MAX_SECONDS:
                        raise ValueError("XLSX exceeds XML processing time limit")
                    if event == "start":
                        if element.getparent() is None and element.getroottree().docinfo.doctype:
                            raise ValueError("DTD is not allowed in XLSX XML")
                        if element.tag == NS + "c":
                            in_cell = True
                        if element.tag == NS + "row":
                            row_number = int(element.get("r", str(previous_row + 1)))
                            previous_column = 0
                            previous_empty_reference = None
                            if not previous_row < row_number <= 1_048_576:
                                raise ValueError("Invalid XLSX row order or coordinate")
                        continue
                    if element.tag == NS + "c":
                        in_cell = False
                        xml_cells += 1
                        if xml_cells % 4096 == 0 and (xml_cells > MAX_XML_CELLS or monotonic() - started > MAX_SECONDS):
                            raise ValueError("XLSX exceeds XML processing work/time limit")
                        # Formatting-only cells dominate exported workbooks. No value,
                        # style or date conversion is needed; resolve their coordinate
                        # only if a subsequent cell omits its own reference.
                        if len(element) == 0 and element.get("r"):
                            previous_empty_reference = str(element.get("r"))
                            _release(element)
                            continue
                        coordinate = element.get("r")
                        if previous_empty_reference is not None and coordinate is None:
                            _, previous_column = coordinate_to_tuple(previous_empty_reference)
                        previous_empty_reference = None
                        cell_row, column = coordinate_to_tuple(coordinate) if coordinate else (row_number, previous_column + 1)
                        if cell_row != row_number or not previous_column < column <= 16_384:
                            raise ValueError("Invalid XLSX cell order or coordinate")
                        previous_column = column
                        value = cell_value(element)
                        if value is not None and value != "":
                            text_chars += len(str(value))
                            if text_chars > MAX_TEXT_CHARS:
                                raise ValueError("XLSX extracted text exceeds memory limit")
                            values[column] = value
                            if element.find(NS + "f") is not None and element.findtext(NS + "v") in {None, ""}:
                                uncached.append(column)
                        _release(element)
                    elif element.tag == NS + "row":
                        previous_row = row_number
                        if values:
                            populated_rows += 1
                            width = max(values)
                            allocated_cells += width
                            if populated_rows > MAX_ROWS or allocated_cells > MAX_CELLS:
                                raise ValueError("XLSX populated rows/cells exceed memory limit")
                            yield title, row_number, [values.get(c) for c in range(1, width + 1)], uncached
                        values, uncached = {}, []
                        _release(element)
                    elif not in_cell:
                        _release(element)
