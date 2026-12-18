"""Readers for legacy Word, saved HTML and mislabeled plain text."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.exceptions import UnsupportedDocumentError
from app.domain.models import ParsedDocument, ProcessingStatus
from app.parsers.docx import DocxParser
from app.parsers.text import TextParser
from app.parsers.xls import OLE_SIGNATURE, LegacySpreadsheetParser


class BinaryTextParser:
    version = "binary_text_parser:v1"
    supported_mime_types = frozenset({"application/octet-stream"})

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        if content.startswith(OLE_SIGNATURE):
            parsed = await LegacySpreadsheetParser().parse(content, file_name=file_name)
            parsed.parser_version = self.version
            parsed.warnings.append("Generic Drive MIME: content decoded as legacy XLS")
            return parsed
        try:
            value = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UnsupportedDocumentError("Binary file is not UTF-8 text") from exc
        if any(ord(c) < 32 and c not in "\t\r\n" for c in value):
            raise UnsupportedDocumentError("Binary file contains non-text control characters")
        parsed = await TextParser().parse(content, file_name=file_name)
        parsed.parser_version = self.version
        parsed.warnings.append("Drive MIME type is generic; content validated as UTF-8 text")
        return parsed


class _HTMLText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "head"}:
            self.hidden.append(tag)
        if not self.hidden and tag in {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "td", "th"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.hidden and self.hidden[-1] == tag:
            self.hidden.pop()
        if not self.hidden and tag in {"p", "div", "tr", "li", "td", "th"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


class HtmlParser:
    version = "html_parser:v1"
    supported_mime_types = frozenset({"text/html"})

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        raw = await TextParser().parse(content, file_name="input.txt")
        reader = _HTMLText()
        reader.feed(raw.original_text)
        reader.close()
        parsed = await TextParser().parse("".join(reader.parts).encode(), file_name="output.txt")
        parsed.parser_version = self.version
        parsed.warnings.extend(raw.warnings)
        return parsed


class LegacyWordParser:
    version = "legacy_word_parser:v1"
    supported_mime_types = frozenset({"application/msword"})

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        if content.startswith(b"PK\x03\x04"):
            parsed = await DocxParser().parse(content, file_name=file_name)
            parsed.parser_version = self.version
            parsed.warnings.append("Word file is internally DOCX despite its legacy MIME/extension")
            return parsed
        value = await asyncio.to_thread(self._extract, content)
        parsed = await TextParser().parse(value, file_name="converted.txt")
        parsed.parser_version = self.version
        parsed.warnings.append("Legacy Word text extracted; pagination and layout are not preserved")
        return parsed

    @staticmethod
    def _extract(content: bytes) -> bytes:
        if not content.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
            raise ValueError("Legacy Word file does not have an OLE signature")
        executable = shutil.which("antiword")
        if executable is None:
            raise RuntimeError("Legacy Word requires antiword (included in Docker image)")
        with TemporaryDirectory(prefix="ragbot-doc-") as directory:
            path = Path(directory) / "input.doc"
            path.write_bytes(content)
            result = subprocess.run(  # noqa: S603
                [executable, "-m", "UTF-8.txt", str(path)],
                capture_output=True, timeout=30, check=False,
            )
        if result.returncode:
            raise ValueError("antiword could not read this Word document")
        if len(result.stdout) > 20_000_000:
            raise ValueError("Legacy Word extracted text exceeds limit")
        return result.stdout


class IgnoredFileParser:
    version = "ignored_file:v1"
    supported_mime_types = frozenset({"text/css", "application/zip"})

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        return ParsedDocument(status=ProcessingStatus.SKIPPED, parser_version=self.version,
            warnings=["Not indexed: Office lock file, stylesheet or backup archive; original retained in Drive"])


class VideoFileParser:
    version = "ignored_video:v1"
    supported_mime_types = frozenset({"video/quicktime"})

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        return ParsedDocument(status=ProcessingStatus.SKIPPED, parser_version=self.version,
            warnings=["Video is not supported by document text/OCR ingestion; original retained in Drive"])
