from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from app.domain.models import DocumentType


def identifier_pattern(value: str, *, postgres: bool = False, allow_bare: bool = False) -> str:
    escaped = re.escape(value)
    if re.fullmatch(r"\d{1,4}[a-z]?", value, re.I):
        boundary = r"\y" if postgres else r"\b"
        bare = rf"|(?:^|[/_ ]){escaped}(?:$|[/_ ])" if allow_bare else ""
        return rf"(?i)(?:{boundary}(?:we|wohnung|wohneinheit|apartment)\s*[-:#]?\s*0*{escaped}(?![0-9a-z]){bare})"
    return rf"(?i)(?<![a-z0-9]){escaped}(?![a-z0-9])"


class RetrievalFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_types: list[DocumentType] = Field(default_factory=list)
    tax_year: int | None = Field(default=None, ge=1900, le=2200)
    folder_path: str | None = Field(default=None, min_length=1, max_length=1000)
    unit_id: str | None = Field(default=None, pattern=r"^\d{1,4}[A-Za-z]?$")
    account_label: str | None = Field(default=None, min_length=1, max_length=255)

    def pinecone(self) -> dict[str, object]:
        result: dict[str, object] = {}
        if self.document_types:
            result["document_type"] = {"$in": [str(item) for item in self.document_types]}
        if self.tax_year is not None:
            result["tax_year"] = self.tax_year
        if self.account_label:
            result["account_label"] = self.account_label
        # Path-prefix and unit-boundary filtering is authoritative in PostgreSQL hydration.
        return result
