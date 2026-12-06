"""Request and response models (validated automatically by FastAPI)."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def _to_str_list(value: Any) -> list[str]:
    """LLMs sometimes return a string or objects where a list of strings is
    expected. Coerce instead of failing the whole request."""
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    out = []
    for item in value:
        if isinstance(item, dict):
            item = ", ".join(f"{k}: {v}" for k, v in item.items())
        out.append(str(item))
    return out


class AskRequest(BaseModel):
    client_name: str = Field(default="Client", max_length=120)
    case_number: int = Field(ge=1)
    question: str = Field(min_length=3, max_length=2000)


class Source(BaseModel):
    filename: str
    page: int


class AskResponse(BaseModel):
    client: str
    case_number: int
    answer: str
    answered: bool  # False when the model abstained (answer not in the documents)
    sources: list[Source]


class UploadResponse(BaseModel):
    case_number: int
    filename: str
    total_pages: int
    total_chunks_saved: int


class IndexedDocument(BaseModel):
    case_number: int
    filename: str
    pages: int
    chunks: int


class ExtractedData(BaseModel):
    parties: list[str] = []
    deadlines: list[str] = []
    action_items: list[str] = []
    summary: str = ""

    @field_validator("parties", "deadlines", "action_items", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return _to_str_list(v)

    @field_validator("summary", mode="before")
    @classmethod
    def _summary(cls, v: Any) -> str:
        return " ".join(v) if isinstance(v, list) else str(v or "")


class ExtractResponse(BaseModel):
    filename: str
    truncated: bool  # True when only the first part of a long document was analysed
    extracted_data: ExtractedData


class RedFlag(BaseModel):
    clause: str = ""
    reason: str = ""


class RiskReport(BaseModel):
    risk_level: Literal["Low", "Medium", "High", "Unknown"] = "Unknown"
    red_flags: list[RedFlag] = []
    missing_clauses: list[str] = []
    recommendation: str = ""

    @field_validator("risk_level", mode="before")
    @classmethod
    def _level(cls, v: Any) -> str:
        level = str(v or "").strip().capitalize()
        return level if level in {"Low", "Medium", "High"} else "Unknown"

    @field_validator("missing_clauses", mode="before")
    @classmethod
    def _missing(cls, v: Any) -> list[str]:
        return _to_str_list(v)

    @field_validator("red_flags", mode="before")
    @classmethod
    def _flags(cls, v: Any) -> list:
        if not isinstance(v, list):
            return []
        return [f if isinstance(f, dict) else {"clause": str(f), "reason": ""} for f in v]


class RiskResponse(BaseModel):
    filename: str
    truncated: bool
    risk_report: RiskReport
