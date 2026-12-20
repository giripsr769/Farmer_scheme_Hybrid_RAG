from pydantic import BaseModel, Field, field_validator


class Scheme(BaseModel):
    """One scheme record from the JSON file. Missing/None fields become ''."""

    name: str
    url: str
    state: str = ""
    details: str = ""
    benefits: str = ""
    eligibility: str = ""
    exclusions: str = ""
    application_process: str = ""
    documents_required: str = ""
    faqs: str = ""
    sources: str = ""

    @field_validator("*", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return "" if v is None else v


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class SourceRef(BaseModel):
    scheme: str
    state: str
    url: str
    section: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceRef]
    session_id: str
    flags: list[str] = Field(default_factory=list, description="Guardrail events, e.g. pii_masked")
