from io import BytesIO

import pymupdf
from docx import Document
from docx.oxml import OxmlElement
from openpyxl import Workbook
from openpyxl.comments import Comment
from PIL import Image

from app.integrations.google_drive import GoogleDriveDocumentSource
from app.integrations.ocr import TesseractOCRProvider
from app.parsers.docx import DocxParser
from app.parsers.pdf import PdfParser
from app.parsers.spreadsheet import SpreadsheetParser


async def test_drive_slash_in_filename_is_not_a_folder():
    drive = GoogleDriveDocumentSource(None, root_folder_id="root")
    drive._list_children = lambda _: [
        {"id": "f", "name": "Rent 2020/2021.pdf", "mimeType": "application/pdf"}
    ]
    files = [f async for f in drive.list_documents()]
    assert files[0].folder_path == "."
    assert files[0].name == "Rent 2020/2021.pdf"


async def test_word_textbox_is_retained_without_duplicate_body():
    document = Document()
    document.add_paragraph("Main contract evidence")
    outer = document.add_paragraph()._p
    box = OxmlElement("w:txbxContent")
    paragraph = OxmlElement("w:p")
    run = OxmlElement("w:r")
    value = OxmlElement("w:t")
    value.text = "Contact address hidden in textbox"
    run.append(value)
    paragraph.append(run)
    box.append(paragraph)
    outer.append(box)
    stream = BytesIO()
    document.save(stream)
    parsed = await DocxParser().parse(stream.getvalue(), file_name="contract.docx")
    assert "Contact address hidden in textbox" in parsed.original_text
    assert parsed.original_text.count("Main contract evidence") == 1


async def test_excel_comments_keep_original_cell_and_empty_row_anchors():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Rent"
    sheet.append(["Month", "Amount"])
    sheet.append(["May", 1234])
    sheet["B2"].comment = Comment("Landlord paid this amount", "Owner")
    sheet["C5"].comment = Comment("Vacant period", "Owner")
    stream = BytesIO()
    workbook.save(stream)
    parsed = await SpreadsheetParser().parse(stream.getvalue(), file_name="rent.xlsx")
    row = next(r for r in parsed.rows if r.row_number == 2)
    assert row.values[:2] == ["May", "1234"]
    assert "Comment B2: Landlord paid this amount" in SpreadsheetParser.render_row(row)
    assert any(r.row_number == 5 and "Vacant period" in r.values for r in parsed.rows)


async def test_pdf_mixed_page_ocr_preserves_digital_values_and_annotations():
    stream = BytesIO()
    with Image.new("RGB", (500, 500), "white") as image:
        image.save(stream, format="PNG")
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=500)
        page.insert_image(page.rect, stream=stream.getvalue())
        page.insert_text((20, 40), "Digital amount 1234 EUR " * 5)
        page.add_freetext_annot(pymupdf.Rect(20, 100, 300, 180), "email@example.test")
        data = pdf.tobytes()

    class OCR:
        async def process_pdf_pages(self, content, indexes):
            assert indexes == [0]
            return ["Missing raster label: monthly rent"]

    parsed = await PdfParser(ocr_enabled=True, ocr_provider=OCR()).parse(data, file_name="form.pdf")
    assert parsed.status == "ready"
    assert "Digital amount 1234 EUR" in parsed.original_text
    assert "email@example.test" in parsed.original_text
    assert "Missing raster label: monthly rent" in parsed.original_text
    assert (await PdfParser().parse(data, file_name="form.pdf")).status == "requires_ocr"


def test_sparse_image_rotations_recover_numbers_without_preserving_noise(monkeypatch):
    import pytesseract

    provider = TesseractOCRProvider()
    monkeypatch.setattr(provider, "_recognize", lambda _: "Trl")
    angles = []

    def recognize(image, **kwargs):
        angles.append(image.size)
        return {
            "text": ["17,73", "m²", "!"],
            "conf": [95, 90, 2],
            "block_num": [1, 1, 1],
            "par_num": [1, 1, 1],
            "line_num": [1, 1, 1],
        }

    monkeypatch.setattr(pytesseract, "image_to_data", recognize)
    with Image.new("RGB", (100, 200), "white") as image:
        assert provider._recognize_image(image) == "17,73 m²"
    assert angles == [(100, 200), (200, 100), (200, 100)]


def test_sparse_numeric_label_is_reread_before_indexing(monkeypatch):
    import pytesseract

    provider = TesseractOCRProvider()
    monkeypatch.setattr(provider, "_recognize", lambda _: "")
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *args, **kwargs: {
        "text": ["441m"], "conf": [77], "block_num": [1], "par_num": [1],
        "line_num": [1], "left": [20], "top": [20], "width": [30], "height": [10],
    })
    monkeypatch.setattr(pytesseract, "image_to_string", lambda *args, **kwargs: "4,41 m²")
    with Image.new("RGB", (100, 100), "white") as image:
        assert provider._recognize_image(image) == "4,41 m²"
