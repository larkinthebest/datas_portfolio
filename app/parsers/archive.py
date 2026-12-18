from io import BytesIO
from zipfile import ZipFile


def validate_office_archive(content: bytes) -> None:
    """Check advertised expanded size before Office libraries read XML/shared strings."""
    with ZipFile(BytesIO(content)) as archive:
        files = archive.infolist()
        if len(files) > 10_000 or sum(item.file_size for item in files) > 256 * 1024 * 1024:
            raise ValueError("Office archive exceeds expanded size or entry limit")
