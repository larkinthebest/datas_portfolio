from app.integrations.ocr import TesseractOCRProvider


def test_effective_dpi_keeps_normal_pages_at_configured_resolution() -> None:
    provider = TesseractOCRProvider(dpi=300, max_image_pixels=40_000_000)

    assert provider._effective_dpi(595, 842) == 300


def test_effective_dpi_caps_oversized_pages() -> None:
    provider = TesseractOCRProvider(dpi=300, max_image_pixels=40_000_000)

    dpi = provider._effective_dpi(2500, 2500)
    rendered_pixels = 2500 * 2500 * (dpi / 72) ** 2

    assert dpi < 300
    assert rendered_pixels <= 40_000_000
