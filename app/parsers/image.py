from __future__ import annotations

from typing import Protocol

from app.domain.german import normalize_german_text
from app.domain.models import ParsedDocument, ParsedPage, ProcessingStatus


class ImageOCRProvider(Protocol):
    async def process_image(self, content: bytes) -> list[str]: ...


class ImageParser:
    version = "image_parser:v3"
    supported_mime_types = frozenset({
        "image/jpeg", "image/png", "image/heif", "image/heic", "image/tiff",
        "image/bmp", "image/webp", "image/gif",
    })

    def __init__(self, *, ocr_enabled: bool = False,
                 ocr_provider: ImageOCRProvider | None = None) -> None:
        self.ocr_enabled = ocr_enabled
        self.ocr_provider = ocr_provider

    async def parse(self, content: bytes, *, file_name: str) -> ParsedDocument:
        if not self.ocr_enabled or self.ocr_provider is None:
            return ParsedDocument(status=ProcessingStatus.REQUIRES_OCR,
                parser_version=self.version, warnings=["Image requires OCR"])
        texts = await self.ocr_provider.process_image(content)
        original = "\n\n".join(texts)
        normalized = normalize_german_text(original)
        unreadable = [str(i) for i, value in enumerate(texts, 1) if not value.strip()]
        warnings = ["Text includes OCR; verify numbers against the original image"]
        if unreadable:
            warnings.append("No text recognized in image frames: " + ", ".join(unreadable))
        quality_rejected = sum(c.isalnum() for c in normalized) < 12
        if quality_rejected:
            warnings.append("OCR quality rejected: too little meaningful text for a searchable document")
        return ParsedDocument(
            pages=[ParsedPage(page_number=i, text=value, char_count=len(value.strip()),
                              has_text_layer=False) for i, value in enumerate(texts, 1)],
            original_text=original, normalized_text=normalized,
            status=ProcessingStatus.READY if normalized and not unreadable and not quality_rejected else ProcessingStatus.REQUIRES_OCR,
            parser_version=self.version, warnings=warnings,
        )
