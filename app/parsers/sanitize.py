"""Make extracted text safe for PostgreSQL without silently joining characters."""
from __future__ import annotations

from typing import Any

from app.domain.models import ParsedDocument


def sanitize_extracted_text(parsed: ParsedDocument) -> ParsedDocument:
    changed = False

    def clean(value: Any) -> Any:
        nonlocal changed
        if isinstance(value, str):
            if "\x00" in value:
                changed = True
                return value.replace("\x00", "\ufffd")
            return value
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        return value

    payload = clean(parsed.model_dump())
    if not changed:
        return parsed
    result = ParsedDocument.model_validate(payload)
    result.warnings.append(
        "Unmapped NUL characters replaced with �; verify affected text and numbers against the original"
    )
    return result
