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
    filename: str | None = None  # limit the search to one document of the case


class Source(BaseModel):
    filename: str
    page: int
    excerpt: str  # the retrieved text, so the user can verify the answer


class Quote(BaseModel):
    """One sentence of the answer, copied character for character from a document."""

    id: str
    text: str
    filename: str
    page: int
    start: int  # character offset in the page text, for highlighting


class AskResponse(BaseModel):
    client: str
    case_number: int
    answer: str  # the quotes joined, each followed by its citation
    answered: bool  # False when the documents do not contain the answer
    mode: Literal["llm", "extractive"]  # who selected the sentences
    quotes: list[Quote]  # the answer itself: verbatim document text only
    sources: list[Source]


class PageText(BaseModel):
    case_number: int
    filename: str
    page: int
    text: str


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
    quote: str = ""  # verbatim document text (replaced by the server with the exact match)
    page: int | None = None
    verified: bool = False

    @field_validator("clause", "reason", "quote", mode="before")
    @classmethod
    def _text(cls, v: Any) -> str:
        return str(v or "")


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
    discarded: int = 0  # red flags dropped because their quote was not found


class DocumentRef(BaseModel):
    """Points to a document that is already indexed."""

    case_number: int = Field(ge=1)
    filename: str = Field(min_length=1)


class DeleteResponse(BaseModel):
    case_number: int
    filename: str
    chunks_deleted: int


class TimelineEvent(BaseModel):
    date: str = ""
    date_iso: str | None = None
    description: str = ""
    page: int | None = None
    is_deadline: bool = False
    quote: str = ""  # verbatim document text that states the event
    verified: bool = False

    @field_validator("page", mode="before")
    @classmethod
    def _page(cls, v: Any) -> int | None:
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    @field_validator("date", "description", "quote", mode="before")
    @classmethod
    def _text(cls, v: Any) -> str:
        return str(v or "")

    @field_validator("date_iso", mode="before")
    @classmethod
    def _iso(cls, v: Any) -> str | None:
        v = str(v or "").strip()
        return v if len(v) == 10 and v[4] == "-" and v[7] == "-" else None


class TimelineResponse(BaseModel):
    case_number: int
    filename: str
    truncated: bool
    events: list[TimelineEvent]
    discarded: int = 0  # events dropped because their quote was not found in the document


class ClientBrief(BaseModel):
    document_type: str = ""
    plain_summary: str = ""
    key_points: list[str] = []
    client_must_do: list[str] = []
    watch_out_for: list[str] = []

    @field_validator("key_points", "client_must_do", "watch_out_for", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return _to_str_list(v)

    @field_validator("document_type", "plain_summary", mode="before")
    @classmethod
    def _text(cls, v: Any) -> str:
        return " ".join(map(str, v)) if isinstance(v, list) else str(v or "")


class BriefResponse(BaseModel):
    case_number: int
    filename: str
    truncated: bool
    brief: ClientBrief
