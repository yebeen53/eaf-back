from __future__ import annotations

from pydantic import BaseModel

class SearchSpec(BaseModel):
    min: float
    max: float
    step: float | None = None
    fixed: bool = False
