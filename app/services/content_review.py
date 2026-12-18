"""Explicit visual review decisions, valid only for one exact file revision."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContentReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    blank_pages: list[Annotated[int, Field(strict=True, ge=1, le=3000)]] = Field(default_factory=list, max_length=3000)
    skip_reason: str | None = Field(default=None, min_length=1, max_length=1000)
    note: str = Field(min_length=1, max_length=2000)
    reviewed_at: datetime

    @model_validator(mode="after")
    def validate_decision(self) -> ContentReview:
        if bool(self.blank_pages) == bool(self.skip_reason):
            raise ValueError("Specify reviewed blank pages or a whole-file skip reason, exclusively")
        if len(set(self.blank_pages)) != len(self.blank_pages):
            raise ValueError("Reviewed page numbers must be unique")
        return self
