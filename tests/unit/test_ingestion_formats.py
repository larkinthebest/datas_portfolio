from io import BytesIO

import pymupdf
import pytest
from openpyxl import Workbook
from PIL import Image

from app.core.exceptions import UnsupportedDocumentError
from app.domain.models import ProcessingStatus
from app.integrations.ocr import TesseractOCRProvider
from app.parsers.extra import BinaryTextParser, HtmlParser
from app.parsers.image import ImageParser
from app.parsers.pdf import PdfParser
from app.parsers.registry import ParserRegistry
from app.parsers.spreadsheet import SpreadsheetParser


async def test_generic_binary_accepts_utf8_but_rejects_binary():
    parsed = await BinaryTextParser().parse("Аренда: 100 EUR".encode(), file_name="no extension")
    assert "100 EUR" in parsed.normalized_text
    for value in (b"\x00binary", b"\xff\xfe\x02"):
        with pytest.raises(UnsupportedDocumentError):
            await BinaryTextParser().parse(value, file_name="unknown")


async def test_html_keeps_ticket_and_excludes_code():
    parsed = await HtmlParser().parse(
        b"<html><head><style>private css</style></head><body><p>Ticket &amp; 42</p>"
        b"<script>execute()</script><table><tr><td>A</td><td>B</td></tr></table></body></html>",
        file_name="ticket.html")
    assert "Ticket & 42" in parsed.original_text
    assert "execute" not in parsed.original_text and "private css" not in parsed.original_text
    assert "A\n\nB" in parsed.original_text


async def test_lock_files_and_auxiliary_formats_have_explicit_skipped_status():
    registry = ParserRegistry([SpreadsheetParser()])
    for mime, name in [("application/zip", "backup.zip"), ("text/css", "styles.css"),
                       (next(iter(SpreadsheetParser.supported_mime_types)), "~$book.xlsx")]:
        parsed = await registry.get(mime, file_name=name).parse(b"", file_name=name)
        assert parsed.status == ProcessingStatus.SKIPPED
        assert parsed.warnings


async def test_invalid_excel_date_keeps_original_numeric_value():
    book = Workbook()
    book.active['A13'] = 6692259
    book.active['A13'].number_format = "dd.mm.yyyy"
    output = BytesIO()
    book.save(output)
    parsed = await SpreadsheetParser().parse(output.getvalue(), file_name="date.xlsx")
    assert parsed.status == ProcessingStatus.READY
    assert parsed.rows[0].row_number == 13
    assert "6692259" in parsed.rows[0].values[0]
    assert "invalid Excel date" in parsed.rows[0].values[0]


async def test_image_ocr_disabled_and_empty_results_are_not_ready():
    assert (await ImageParser().parse(b"", file_name="scan.jpg")).status == ProcessingStatus.REQUIRES_OCR

    class OCR:
        async def process_image(self, content):
            return ["Account 42 EUR", ""]

    parsed = await ImageParser(ocr_enabled=True, ocr_provider=OCR()).parse(b"", file_name="scan.tif")
    assert parsed.status == ProcessingStatus.REQUIRES_OCR
    assert "Account 42" in parsed.original_text
    assert parsed.pages[0].has_text_layer is False


async def test_image_ocr_flattens_transparency_and_preserves_frame_numbers(monkeypatch):
    import pytesseract
    seen = []

    def fake(image, **kwargs):
        seen.append((image.mode, image.getpixel((0, 0)), kwargs))
        return "Invoice total 42 EUR"

    monkeypatch.setattr(pytesseract, "image_to_string", fake)
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *args, **kwargs: {"text": []})
    output = BytesIO()
    with Image.new("RGBA", (20, 20), (0, 0, 0, 0)) as image:
        image.save(output, format="PNG")
    provider = TesseractOCRProvider()
    parsed = await ImageParser(ocr_enabled=True, ocr_provider=provider).parse(output.getvalue(), file_name="scan.png")
    assert parsed.status == ProcessingStatus.READY
    assert parsed.pages[0].page_number == 1
    assert seen[0][:2] == ("RGB", (255, 255, 255))
    assert seen[0][2]['timeout'] == 120
    with pytest.raises(ValueError, match="pixel limit"):
        await TesseractOCRProvider(max_image_pixels=10).process_image(output.getvalue())


async def test_pdf_uses_original_pages_and_preserves_partial_text():
    class OCR:
        async def process_pdf(self, content):
            raise AssertionError("Should not copy damaged PDF objects")

        async def process_pdf_pages(self, content, indexes):
            assert indexes == [1, 2]
            return ["Recognized scan", ""]

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), "Digital text retained")
        for _ in range(2):
            page = pdf.new_page()
            page.draw_rect(pymupdf.Rect(30, 30, 100, 100), fill=(0, 0, 0))
        data = pdf.tobytes()
    parsed = await PdfParser(min_text_chars=10, ocr_enabled=True, ocr_provider=OCR()).parse(data, file_name="scan.pdf")
    assert parsed.status == ProcessingStatus.REQUIRES_OCR
    assert "Digital text retained" in parsed.original_text
    assert "Recognized scan" in parsed.normalized_text
    assert "Unreadable pages: 3" in parsed.warnings


async def test_pdf_over_old_page_limit_keeps_last_page():
    with pymupdf.open() as pdf:
        for _ in range(501):
            pdf.new_page()
        pdf[-1].insert_text((30, 30), "Last page evidence")
        data = pdf.tobytes()
    parsed = await PdfParser(min_text_chars=10).parse(data, file_name="large.pdf")
    assert parsed.status == ProcessingStatus.READY
    assert parsed.pages[-1].page_number == 501
    assert "Last page evidence" in parsed.original_text


def test_blank_scan_detection_ignores_border_but_keeps_small_content():
    from PIL import ImageDraw
    with Image.new("L", (1000, 1000), 255) as image:
        drawing = ImageDraw.Draw(image)
        drawing.rectangle((0, 0, 20, 1000), fill=90)
        assert TesseractOCRProvider._is_blank_scan(image)
        drawing.rectangle((480, 480, 495, 495), fill=90)
        assert not TesseractOCRProvider._is_blank_scan(image)


async def test_confirmed_blank_scan_does_not_block_readable_pdf():
    class OCR:
        async def process_pdf(self, content):
            return [""]

        async def blank_pdf_pages(self, content, indexes):
            assert indexes == [1]
            return [1]

    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), "Original readable evidence")
        pdf.new_page().draw_rect(pymupdf.Rect(0, 0, 10, 842), fill=(0, 0, 0))
        data = pdf.tobytes()
    parsed = await PdfParser(min_text_chars=10, ocr_enabled=True, ocr_provider=OCR()).parse(data, file_name="scan.pdf")
    assert parsed.status == ProcessingStatus.READY
    assert parsed.pages[1].is_blank
    assert any("appear blank" in warning for warning in parsed.warnings)


def test_ocr_page_timeout_retries_without_aborting_other_pages(monkeypatch):
    import pytesseract
    attempts = []

    def recognize(image, **kwargs):
        attempts.append((image.size, kwargs.get("config")))
        if len(attempts) == 1:
            raise RuntimeError("Tesseract process timeout")
        return "Recovered 125 EUR"

    monkeypatch.setattr(pytesseract, "image_to_string", recognize)
    with Image.new("RGB", (3000, 4000), "white") as image:
        assert TesseractOCRProvider()._recognize(image) == "Recovered 125 EUR"
    assert attempts[1][0] == (1800, 2400)
    assert attempts[1][1] == "--psm 11"


def test_exhausted_ocr_timeout_returns_unreadable_without_inventing_text(monkeypatch):
    import pytesseract

    def recognize(image, **kwargs):
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(pytesseract, "image_to_string", recognize)
    with Image.new("RGB", (20, 20), "white") as image:
        assert TesseractOCRProvider()._recognize(image) == ""


async def test_cached_ocr_only_sends_missing_pages_to_provider():
    class OCR:
        async def process_pdf(self, content):
            raise AssertionError("use selected pages")

        async def process_pdf_pages(self, content, indexes):
            assert indexes == [1]
            return ["Recovered second page"]

    with pymupdf.open() as pdf:
        for _ in range(2):
            pdf.new_page().draw_rect(pymupdf.Rect(30, 30, 90, 90), fill=(0, 0, 0))
        data = pdf.tobytes()
    parsed = await PdfParser(ocr_enabled=True, ocr_provider=OCR()).parse(
        data, file_name="scan.pdf", cached_ocr={1: "Previously recognized evidence"})
    assert parsed.status == ProcessingStatus.READY
    assert parsed.pages[0].text == "Previously recognized evidence"
    assert parsed.pages[1].text == "Recovered second page"
