"""Data shapes for call records and audit verdicts.

Every call that enters the system is validated against CallRecord.
Anything that fails validation is quarantined, never silently dropped.
"""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Turn(BaseModel):
    speaker: Literal["agent", "borrower"]
    text: str


class LoanInfo(BaseModel):
    lender: str = Field(min_length=1)
    borrower_name: str = Field(min_length=1)
    overdue_amount: int = Field(ge=0)
    late_fee: int = Field(default=0, ge=0)


class CallRecord(BaseModel):
    call_id: str = Field(min_length=1)
    borrower_id: str = Field(min_length=1)
    started_at: datetime
    duration_seconds: int = Field(ge=0, le=6 * 3600)
    loan: LoanInfo
    turns: list[Turn]

    @field_validator("started_at")
    @classmethod
    def must_have_timezone(cls, value):
        # Calling-hour rules depend on the borrower's local time.
        # A timestamp without a timezone cannot be judged, so we reject it.
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("started_at must include a timezone offset")
        return value


SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3, "critical": 4}

STATUS_PASS = "PASS"
STATUS_VIOLATION = "VIOLATION"
STATUS_REVIEW = "NEEDS_REVIEW"


class Finding(BaseModel):
    rule_id: str
    severity: Literal["low", "medium", "high", "critical"]
    message: str
    turn_index: Optional[int] = None
    evidence: str = ""
    source: Literal["rule", "classifier", "llm"] = "rule"


class Verdict(BaseModel):
    call_id: str
    status: Literal["PASS", "VIOLATION", "NEEDS_REVIEW"]
    max_severity: Optional[str] = None
    findings: list[Finding] = Field(default_factory=list)
    review_reasons: list[str] = Field(default_factory=list)


class QuarantinedRecord(BaseModel):
    line_number: int
    call_id: Optional[str] = None
    reason: str
