from __future__ import annotations

import asyncio
import math
from io import BytesIO
from typing import TYPE_CHECKING

import pymupdf as fitz
import structlog

if TYPE_CHECKING:
    from PIL.Image import Image


class TesseractOCRProvider:
    def __init__(
        self,
        *,
        languages: str = "deu+eng+rus",
        dpi: int = 300,
        max_image_pixels: int = 40_000_000,
        timeout_seconds: int = 120,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.languages = languages
        self.dpi = dpi
        self.max_image_pixels = max_image_pixels

    async def process_pdf(self, content: bytes) -> list[str]:
        return await asyncio.to_thread(self._process, content)

    async def process_pdf_pages(self, content: bytes, indexes: list[int]) -> list[str]:
        return await asyncio.to_thread(self._process, content, indexes)

    async def process_image(self, content: bytes) -> list[str]:
        return await asyncio.to_thread(self._process_image, content)

    async def blank_pdf_pages(self, content: bytes, indexes: list[int]) -> list[int]:
        return await asyncio.to_thread(self._blank_pdf_pages, content, indexes)

    def _blank_pdf_pages(self, content: bytes, indexes: list[int]) -> list[int]:
        from PIL import Image

        result = []
        with fitz.open(stream=content, filetype="pdf") as document:
            for index in indexes:
                page = document[index]
                dpi = min(96, self._effective_dpi(page.rect.width, page.rect.height))
                pixmap = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
                with Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples) as image:
                    if self._is_blank_scan(image):
                        result.append(index)
        return result

    @staticmethod
    def _is_blank_scan(image: Image) -> bool:
        # Only used after both OCR attempts return empty. Ignore the outer scanner
        # frame, but retain even small dark marks in the page interior for review.
        width, height = image.size
        with image.crop((int(width * .03), int(height * .03),
                         int(width * .97), int(height * .97))) as interior:
            histogram = interior.histogram()
            pixels = sum(histogram)
            return bool(pixels and sum(histogram[:200]) / pixels < .0001
                        and sum(histogram[:100]) / pixels < .000001)

    def _process_image(self, content: bytes) -> list[str]:
        from PIL import Image, ImageOps

        if content[4:8] == b"ftyp":
            from pillow_heif import register_heif_opener
            register_heif_opener(thumbnails=False)
        with Image.open(BytesIO(content)) as source:
            frames = getattr(source, "n_frames", 1)
            if frames > 100:
                raise ValueError("Image exceeds 100 frame limit")
            texts = []
            total_pixels = 0
            for index in range(frames):
                source.seek(index)
                pixels = source.width * source.height
                total_pixels += pixels
                if pixels > self.max_image_pixels or total_pixels > self.max_image_pixels * 10:
                    raise ValueError("Image exceeds OCR pixel limit")
                with ImageOps.exif_transpose(source) as oriented, oriented.convert("RGBA") as rgba:
                    with Image.new("RGB", rgba.size, "white") as image:
                        image.paste(rgba, mask=rgba.getchannel("A"))
                        texts.append(self._recognize_image(image))
            return texts

    def _process(self, content: bytes, indexes: list[int] | None = None) -> list[str]:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Install OCR dependencies with pip install -e '.[ocr]'") from exc
        document = fitz.open(stream=content, filetype="pdf")
        try:
            texts: list[str] = []
            for index in indexes if indexes is not None else range(len(document)):
                page = document[index]
                render_dpi = self._effective_dpi(page.rect.width, page.rect.height)
                pixmap = page.get_pixmap(
                    dpi=render_dpi,
                    alpha=False,
                    colorspace=fitz.csRGB,
                )
                image = Image.frombytes(
                    "RGB",
                    (pixmap.width, pixmap.height),
                    pixmap.samples,
                )
                try:
                    texts.append(self._recognize(image))
                finally:
                    image.close()
            return texts
        finally:
            document.close()

    def _recognize_image(self, image: Image) -> str:
        """Retry sparse standalone images in both text orientations, keeping confident lines."""
        import re

        import pytesseract
        from PIL import ImageOps

        original = self._recognize(image)
        if sum(c.isalnum() for c in original) >= 80:
            return original
        lines = original.splitlines() if sum(c.isalnum() for c in original) >= 12 else []
        seen = {"".join(line.split()).casefold() for line in lines}
        candidates: list[tuple[int, list[str]]] = []
        with ImageOps.grayscale(image) as gray, ImageOps.autocontrast(gray) as enhanced:
            enhanced.thumbnail((2800, 2800))
            for angle in (0, 90, 270):
                with enhanced.rotate(angle, expand=True) as rotated:
                    try:
                        data = pytesseract.image_to_data(rotated, lang=self.languages,
                            timeout=self.timeout_seconds, config="--psm 11", output_type=pytesseract.Output.DICT)
                    except RuntimeError as exc:
                        if "timeout" not in str(exc).lower():
                            raise
                        continue
                groups: dict[tuple[int, int, int], list[str]] = {}
                for i, word in enumerate(data["text"]):
                    if word.strip() and float(data["conf"][i]) >= 55:
                        # A missed decimal separator changes an area by orders of
                        # magnitude. Re-read its detected region without nearby walls.
                        if re.fullmatch(r"\d{3,}[mм].*", word.strip()) and "left" in data:
                            with enhanced.rotate(angle, expand=True) as retry_image:
                                x, y, w, h = (data[k][i] for k in ("left", "top", "width", "height"))
                                with retry_image.crop((max(0, x-8), max(0, y-8),
                                        min(retry_image.width, x+w+8), min(retry_image.height, y+h+8))) as crop:
                                    try:
                                        with crop.resize((crop.width * 2, crop.height * 2)) as enlarged:
                                            retry = pytesseract.image_to_string(enlarged, lang=self.languages,
                                                timeout=self.timeout_seconds, config="--psm 7").strip()
                                    except RuntimeError as exc:
                                        if "timeout" not in str(exc).lower():
                                            raise
                                        retry = ""
                                    if re.search(r"\d+[,.]\d+", retry):
                                        word = retry
                        group_key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
                        groups.setdefault(group_key, []).append(word.strip())
                candidate: list[str] = []
                for words in groups.values():
                    line = " ".join(words)
                    # Single letters on walls/borders are not document evidence.
                    if sum(c.isalnum() for c in line) < 4 and not re.search(r"\d+[,.]\d+", line):
                        continue
                    candidate.append(line)
                candidates.append((sum(sum(c.isalnum() for c in line) for line in candidate), candidate))
        # The opposite orientation can produce confident nonsense from the same
        # labels. Keep the strongest reading instead of combining upside-down OCR.
        for line in max(candidates, key=lambda item: item[0], default=(0, []))[1]:
            key = "".join(line.split()).casefold()
            if key not in seen:
                seen.add(key)
                lines.append(line)
        return "\n".join(lines)

    def _recognize(self, image: Image) -> str:
        import pytesseract
        from PIL import ImageOps

        try:
            text: str = pytesseract.image_to_string(
                image, lang=self.languages, timeout=self.timeout_seconds)
        except RuntimeError as exc:
            if "timeout" not in str(exc).lower():
                raise
            structlog.get_logger(__name__).warning("ocr_page_timeout", retry="sparse_reduced_image")
            text = ""
        if text.strip():
            return text
        # IDs, sparse labels and faint scans can be missed by automatic page segmentation.
        with ImageOps.grayscale(image) as gray, ImageOps.autocontrast(gray) as enhanced:
            enhanced.thumbnail((2400, 2400))
            try:
                text = pytesseract.image_to_string(enhanced, lang=self.languages,
                    timeout=self.timeout_seconds, config="--psm 11")
            except RuntimeError as exc:
                if "timeout" not in str(exc).lower():
                    raise
                structlog.get_logger(__name__).warning("ocr_page_timeout", retry="exhausted")
                return ""
        # Wide, low-resolution browser/table screenshots can defeat Tesseract's
        # adaptive thresholding on colored backgrounds. Only retry empty output,
        # with a bounded raster, and keep ordinary scans on the existing path.
        pixels = image.width * image.height
        if not text.strip() and image.width >= 3 * image.height and pixels <= 4_000_000:
            scale = min(2.0, math.sqrt(min(self.max_image_pixels, 8_000_000) / pixels))
            with ImageOps.grayscale(image) as gray, gray.resize(
                (max(1, int(gray.width * scale)), max(1, int(gray.height * scale)))
            ) as enlarged, enlarged.point(lambda value: 255 if value > 150 else 0) as binary:
                try:
                    text = pytesseract.image_to_string(binary, lang=self.languages,
                        timeout=self.timeout_seconds, config="--psm 6")
                except RuntimeError as exc:
                    if "timeout" not in str(exc).lower():
                        raise
                    structlog.get_logger(__name__).warning("ocr_page_timeout", retry="wide_image_exhausted")
        return text

    def _effective_dpi(self, width_points: float, height_points: float) -> int:
        pixels_at_configured_dpi = (
            width_points * height_points * (self.dpi / 72) ** 2
        )
        if pixels_at_configured_dpi <= self.max_image_pixels:
            return self.dpi
        scale = math.sqrt(self.max_image_pixels / pixels_at_configured_dpi)
        return max(1, int(self.dpi * scale))
