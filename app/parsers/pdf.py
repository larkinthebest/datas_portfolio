from __future__ import annotations

import asyncio
from time import monotonic

import pymupdf as fitz

from app.domain.german import normalize_german_text
from app.domain.models import ParsedDocument, ParsedPage, ProcessingStatus
from app.parsers.base import OCRProvider


class PdfParser:
    # Successful v2 extraction is unchanged; recovery paths only affect non-ready files.
    version = "pdf_parser:v3"
    supported_mime_types = frozenset({"application/pdf"})

    def __init__(
        self,
        *,
        min_text_chars: int = 80,
        ocr_enabled: bool = False,
        ocr_provider: OCRProvider | None = None,
    ) -> None:
        self.min_text_chars = min_text_chars
        self.ocr_enabled = ocr_enabled
        self.ocr_provider = ocr_provider

    async def parse(self, content: bytes, *, file_name: str,
                    cached_ocr: dict[int, str] | None = None,
                    reviewed_blank_pages: list[int] | None = None) -> ParsedDocument:
        pages = await asyncio.to_thread(self._extract_pages, content)
        reviewed = set(reviewed_blank_pages or [])
        for number in reviewed:
            if not 1 <= number <= len(pages):
                raise ValueError("Reviewed blank page is outside the PDF")
            if pages[number - 1].text.strip():
                raise ValueError("Reviewed blank page contains digital text; refusing to discard it")
            pages[number - 1].is_blank = True
        cached_indexes: set[int] = set()
        for number, value in (cached_ocr or {}).items():
            index = number - 1
            if number not in reviewed and 0 <= index < len(pages) and not pages[index].text.strip() and value.strip():
                pages[index] = ParsedPage(page_number=number, text=value,
                    char_count=len(value.strip()), has_text_layer=False)
                cached_indexes.add(index)
        has_readable_pages = any(page.char_count >= self.min_text_chars for page in pages)
        sparse_indexes = [i for i, page in enumerate(pages) if i + 1 not in reviewed and i not in cached_indexes and (page.char_count < self.min_text_chars or page.requires_image_ocr)
                          and not (has_readable_pages and page.is_blank)]
        needs_ocr = bool(sparse_indexes)
        warnings: list[str] = ["Text includes cached OCR from identical content and processing settings; verify numbers against original pages"] if cached_indexes else []
        if reviewed:
            warnings.append("Visually reviewed pages contain no text to index (original page numbers retained): "
                            + ", ".join(str(number) for number in sorted(reviewed)))
        if needs_ocr:
            if len(sparse_indexes) > 300:
                raise ValueError("PDF exceeds 300 pages requiring OCR per document")
            if not self.ocr_enabled or self.ocr_provider is None:
                return ParsedDocument(
                    pages=pages,
                    original_text="\n\n".join(page.text for page in pages),
                    normalized_text="",
                    status=ProcessingStatus.REQUIRES_OCR,
                    parser_version=self.version,
                    warnings=[*warnings, "PDF has insufficient text layer; OCR is required"],
                )
            # Submit only sparse pages, retaining digital text and physical page numbering.
            def selected_pdf() -> bytes:
                with fitz.open(stream=content, filetype="pdf") as original_pdf, fitz.open() as subset:
                    for index in sparse_indexes:
                        subset.insert_pdf(original_pdf, from_page=index, to_page=index)
                    return bytes(subset.tobytes())
            process_pages = getattr(self.ocr_provider, "process_pdf_pages", None)
            if process_pages is not None:
                # Render the original pages: copying a damaged PDF object graph can fail.
                ocr_texts = await process_pages(content, sparse_indexes)
            else:
                ocr_content = await asyncio.to_thread(selected_pdf)
                ocr_texts = await self.ocr_provider.process_pdf(ocr_content)
            if len(ocr_texts) != len(sparse_indexes):
                raise ValueError("OCR page count does not match submitted pages")
            mixed_failed = [index for index, value in zip(sparse_indexes, ocr_texts, strict=True)
                            if pages[index].requires_image_ocr and not value.strip()]
            for index, text in zip(sparse_indexes, ocr_texts, strict=True):
                # Digital values and form/annotation evidence must never be replaced by OCR.
                prior = pages[index].text
                if prior.strip() and text.strip():
                    text = prior + "\n[Additional OCR; verify against original page]\n" + text
                if not text.strip() and pages[index].text.strip():
                    continue  # Empty OCR must not erase a short but valid digital text layer.
                pages[index] = ParsedPage(page_number=index + 1, text=text,
                    char_count=len(text.strip()), has_text_layer=False)
            warnings.append("Text includes OCR; verify numbers against the original pages")
            if mixed_failed:
                original = "\n\n".join(page.text for page in pages)
                return ParsedDocument(pages=pages, original_text=original,
                    normalized_text=normalize_german_text(original), status=ProcessingStatus.REQUIRES_OCR,
                    parser_version=self.version, warnings=[*warnings, "Mixed-page OCR produced no text: "
                        + ", ".join(str(index + 1) for index in mixed_failed)])
            empty_indexes = [index for index in sparse_indexes if not pages[index].text.strip()]
            blank_pages = getattr(self.ocr_provider, "blank_pdf_pages", None)
            if empty_indexes and blank_pages is not None:
                blank_indexes = await blank_pages(content, empty_indexes)
                for index in blank_indexes:
                    pages[index].is_blank = True
                if blank_indexes:
                    warnings.append("Scanned pages appear blank after OCR and pixel check (3% scanner border excluded): "
                                    + ", ".join(str(index + 1) for index in blank_indexes))
            if any(not pages[index].text.strip() and not pages[index].is_blank for index in sparse_indexes):
                original = "\n\n".join(page.text for page in pages)
                unreadable = ", ".join(str(index + 1) for index in sparse_indexes
                                       if not pages[index].text.strip() and not pages[index].is_blank)
                return ParsedDocument(pages=pages, original_text=original,
                    normalized_text=normalize_german_text(original), status=ProcessingStatus.REQUIRES_OCR,
                    parser_version=self.version, warnings=[*warnings, "Unreadable pages: " + unreadable])
        original = "\n\n".join(page.text for page in pages)
        normalized = normalize_german_text(original)
        if not normalized:
            return ParsedDocument(
                pages=pages,
                original_text=original,
                normalized_text="",
                status=ProcessingStatus.SKIPPED if reviewed and all(p.is_blank for p in pages) else ProcessingStatus.FAILED,
                parser_version=self.version,
                warnings=[*warnings, "Parser produced empty text"],
            )
        return ParsedDocument(
            pages=pages,
            original_text=original,
            normalized_text=normalized,
            parser_version=self.version,
            warnings=warnings,
        )

    @staticmethod
    def _extract_pages(content: bytes) -> list[ParsedPage]:
        document = fitz.open(stream=content, filetype="pdf")
        try:
            if len(document) > 3000:
                raise ValueError("PDF exceeds the 3000 page processing limit")
            result: list[ParsedPage] = []
            started = monotonic()
            total_chars = 0
            for index, page in enumerate(document, start=1):
                if monotonic() - started > 120:
                    raise ValueError("PDF text extraction exceeds 120 second limit")
                text = page.get_text("text")
                raw_count = len(text.strip())
                for widget in page.widgets() or []:
                    value = str(widget.field_value or "").strip()
                    if value:
                        text += f"\n[PDF field metadata] {widget.field_label or widget.field_name}: {value}\n"
                for annotation in page.annots() or []:
                    value = annotation.info.get("content", "").strip()
                    if value and "".join(value.split()) not in "".join(text.split()):
                        text += f"\n[PDF annotation]\n{value}\n"
                area = page.rect.width * page.rect.height
                large_image = area > 0 and any(
                    fitz.Rect(image["bbox"]).get_area() / area > .2 for image in page.get_image_info())
                # Invisible text is a pre-existing OCR layer. Visible values over a
                # raster form do not capture its background labels.
                hidden_chars = sum(len(span["chars"]) for span in page.get_texttrace()
                    if span["type"] == 3 or span.get("opacity", 1) == 0) if large_image else 0
                total_chars += len(text)
                if total_chars > 20_000_000:
                    raise ValueError("PDF text exceeds 20 million character limit")
                stripped_length = len(text.strip())
                result.append(
                    ParsedPage(
                        page_number=index,
                        text=text,
                        char_count=raw_count,
                        requires_image_ocr=bool(large_image and raw_count and hidden_chars < 80),
                        has_text_layer=stripped_length > 0,
                        is_blank=not stripped_length and not page.get_images() and not page.get_drawings(),
                    )
                )
            return result
        finally:
            document.close()
