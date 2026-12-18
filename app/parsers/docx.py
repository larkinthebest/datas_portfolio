from __future__ import annotations

import asyncio
from io import BytesIO
from zipfile import ZipFile

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml import etree

from app.domain.german import normalize_german_text
from app.domain.models import ParsedDocument, ParsedPage, ProcessingStatus
from app.parsers.archive import validate_office_archive


class DocxParser:
    version = "docx_parser:v3"
    supported_mime_types = frozenset(
        {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
    )

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        text = await asyncio.to_thread(self._extract, content)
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
            parser_version=self.version,
        )

    @staticmethod
    def _extract(content: bytes) -> str:
        validate_office_archive(content)
        document = Document(BytesIO(content))
        blocks: list[str] = []
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                blocks.append(item.text)
            elif isinstance(item, Table):
                blocks.extend(" | ".join(cell.text for cell in row.cells) for row in item.rows)
        seen: set[str] = set()
        for section in document.sections:
            for part in (section.header, section.footer, section.first_page_header,
                         section.first_page_footer, section.even_page_header, section.even_page_footer):
                pieces: list[str] = []
                for item in part.iter_inner_content():
                    if isinstance(item, Paragraph):
                        pieces.append(item.text)
                    elif isinstance(item, Table):
                        pieces.extend(" | ".join(cell.text for cell in row.cells) for row in item.rows)
                text = "\n".join(pieces).strip()
                if text and text not in seen:
                    blocks.append(text)
                    seen.add(text)
        # Textboxes, footnotes and nested content are not exposed by iter_inner_content.
        # Preserve the main reading order, then append only previously absent paragraphs.
        compact = "".join("\n".join(blocks).split())
        with ZipFile(BytesIO(content)) as archive:
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            for name in archive.namelist():
                if not (name.startswith("word/") and name.endswith(".xml") and
                        any(part in name for part in ("document", "header", "footer", "footnote", "endnote", "comment"))):
                    continue
                root = etree.fromstring(archive.read(name), etree.XMLParser(resolve_entities=False, no_network=True))
                for paragraph in root.xpath("//w:p[not(.//w:p)]", namespaces=ns):
                    value = "".join(paragraph.xpath(".//w:t/text()", namespaces=ns)).strip()
                    key = "".join(value.split())
                    if key and key not in compact:
                        blocks.append(f"[Word XML: {name}]\n{value}")
                        compact += key
        return "\n".join(blocks)
