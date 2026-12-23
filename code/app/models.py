"""Pydantic v2 data contracts for UC1: Invoice Exception Desk."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DecisionEnum(str, Enum):
    PAY = "pay"
    HOLD = "hold"
    ESCALATE = "escalate"


class ReasonCodeEnum(str, Enum):
    CLEAN_MATCH = "CLEAN_MATCH"
    QTY_SHORT = "QTY_SHORT"
    PRICE_VARIANCE = "PRICE_VARIANCE"
    GST_MISMATCH = "GST_MISMATCH"
    DUPLICATE = "DUPLICATE"
    BANK_CHANGE_RISK = "BANK_CHANGE_RISK"
    VENDOR_BLOCKED = "VENDOR_BLOCKED"
    MISSING_GRN = "MISSING_GRN"
    UNKNOWN_PO = "UNKNOWN_PO"


class OrchestratorPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    selected_specialists: list[str] = Field(default_factory=list)
    skipped_specialists: dict[str, str] = Field(default_factory=dict)
    rationale: str = ""


class Finding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reason_code: ReasonCodeEnum
    severity: str = "medium"
    summary: str
    citations: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class VendorFraudReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    findings: list[Finding] = Field(default_factory=list)
    vendor_id: str = ""
    vendor_status: str = "unknown"
    bank_change_days: int | None = None
    duplicate_invoice_ids: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    summary: str = ""


class LineAudit(BaseModel):
    model_config = ConfigDict(extra="ignore")

    line_id: str
    po_line_no: int
    item_code: str
    qty_invoiced: int
    qty_received: int | None = None
    unit_price: float
    ref_price: float | None = None
    ref_price_source: str = "PO"
    price_variance_pct: float | None = None
    gst_rate_invoiced: int
    gst_rate_expected: int | None = None
    status: str = "OK"
    issues: list[str] = Field(default_factory=list)


class ThreeWayMatchReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    findings: list[Finding] = Field(default_factory=list)
    po_found: bool = True
    grn_ids: list[str] = Field(default_factory=list)
    lines: list[LineAudit] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    summary: str = ""


class AgreementItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    agreement_id: str
    item_code: str
    revised_price: float
    effective_date: str
    applicable: bool
    reason: str


class AgreementsCommsReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    agreements_found: list[AgreementItem] = Field(default_factory=list)
    applicable_revised_prices: dict[str, dict[str, Any]] = Field(default_factory=dict)
    email_present: bool = False
    email_summary: str | None = None
    unsigned_price_claim_ignored: bool = False
    injection_detected: bool = False
    security_flags: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)


class HoldEmailDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    subject: str
    to_vendor: str
    body_markdown: str
    affected_lines: list[str] = Field(default_factory=list)


class ArbiterDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    decision: DecisionEnum
    reason_code: ReasonCodeEnum
    other_reasons: list[ReasonCodeEnum] = Field(default_factory=list)
    amount: float | None = None
    citations: list[str] = Field(default_factory=list)
    needs_human: bool
    summary: str = ""


class InvoiceResult(BaseModel):
    """Exact output shape aligned with schema/result.schema.json plus audit metadata."""

    model_config = ConfigDict(extra="allow")

    case_id: str
    decision: DecisionEnum
    reason_code: ReasonCodeEnum
    amount: float | None
    citations: list[str]
    needs_human: bool
    trace_id: str
    other_reasons: list[str] = Field(default_factory=list)
    lines: list[dict[str, Any]] = Field(default_factory=list)
    run_id: str = ""
    invoice_id: str = ""
    approval_status: str = "pending"
    orchestrator_plan: dict[str, Any] = Field(default_factory=dict)
    conflict_rounds: int = 0
    security_flags: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""
