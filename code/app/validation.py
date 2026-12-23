"""Deterministic AP policy precedence, approval rules, and JSON Schema validation."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from app.config import get_data_dir
from app.models import (
    AgreementsCommsReport,
    ThreeWayMatchReport,
    VendorFraudReport,
)

# AP-POL Section 7.1 exact precedence order.
REASON_PRECEDENCE: tuple[str, ...] = (
    "DUPLICATE",
    "VENDOR_BLOCKED",
    "BANK_CHANGE_RISK",
    "UNKNOWN_PO",
    "MISSING_GRN",
    "QTY_SHORT",
    "PRICE_VARIANCE",
    "GST_MISMATCH",
)

DECISION_BY_REASON: dict[str, str] = {
    "CLEAN_MATCH": "pay",
    "QTY_SHORT": "hold",
    "PRICE_VARIANCE": "hold",
    "GST_MISMATCH": "hold",
    "MISSING_GRN": "hold",
    "DUPLICATE": "escalate",
    "VENDOR_BLOCKED": "escalate",
    "BANK_CHANGE_RISK": "escalate",
    "UNKNOWN_PO": "escalate",
}

APPROVAL_AMOUNT_THRESHOLD = 500_000.0


@dataclass
class ExpectedPolicyVerdict:
    decision: str
    reason_code: str
    other_reasons: list[str]
    needs_human: bool
    amount: float | None
    required_citations: list[str] = field(default_factory=list)


def order_reasons(reasons: set[str] | list[str]) -> list[str]:
    rs = {r for r in reasons if r != "CLEAN_MATCH"}
    return [code for code in REASON_PRECEDENCE if code in rs]


def sanitize_vendor_report(
    vendor_report: VendorFraudReport,
    invoice_header: dict[str, Any],
) -> tuple[VendorFraudReport, list[str]]:
    """Filter out false-positive findings that contradict tool-backed vendor report fields."""
    kept = []
    dropped: list[str] = []
    status_norm = (vendor_report.vendor_status or "").strip().lower()
    bank_days = vendor_report.bank_change_days
    raw_total = invoice_header.get("total")
    total_val = float(raw_total) if raw_total is not None else None
    dup_ids = [d for d in (vendor_report.duplicate_invoice_ids or []) if d]

    for finding in vendor_report.findings:
        code = finding.reason_code.value
        if code == "VENDOR_BLOCKED":
            valid = status_norm == "blocked"
        elif code == "BANK_CHANGE_RISK":
            valid = (
                bank_days is not None
                and 0 <= bank_days <= 30
                and total_val is not None
                and total_val > APPROVAL_AMOUNT_THRESHOLD
            )
        elif code == "DUPLICATE":
            valid = len(dup_ids) > 0
        else:
            valid = False

        if valid:
            kept.append(finding)
        else:
            dropped.append(code)

    if not dropped:
        return vendor_report, []
    return vendor_report.model_copy(update={"findings": kept}), dropped


def compute_expected_policy_verdict(
    *,
    invoice_header: dict[str, Any],
    vendor_report: VendorFraudReport,
    match_report: ThreeWayMatchReport,
    agreements_report: AgreementsCommsReport | None,
) -> ExpectedPolicyVerdict:
    """Derive the authoritative AP-POL verdict from verified specialist evidence."""
    vendor_report, _ = sanitize_vendor_report(vendor_report, invoice_header)
    all_reasons: list[str] = []
    required_cites: list[str] = []

    for f in vendor_report.findings:
        code = f.reason_code.value
        if code != "CLEAN_MATCH":
            all_reasons.append(code)
            required_cites.extend(f.citations)
            if code in ("VENDOR_BLOCKED", "BANK_CHANGE_RISK") and vendor_report.vendor_id:
                required_cites.append(vendor_report.vendor_id)
            if code == "DUPLICATE" and vendor_report.duplicate_invoice_ids:
                required_cites.extend(vendor_report.duplicate_invoice_ids)
    required_cites.extend(vendor_report.citations)

    for f in match_report.findings:
        code = f.reason_code.value
        if code != "CLEAN_MATCH":
            all_reasons.append(code)
            required_cites.extend(f.citations)
    required_cites.extend(match_report.citations)

    if agreements_report:
        required_cites.extend(agreements_report.citations)

    ordered = order_reasons(all_reasons)
    main_reason = ordered[0] if ordered else "CLEAN_MATCH"
    other_reasons = ordered[1:]
    decision = DECISION_BY_REASON[main_reason]
    amount = float(invoice_header["total"]) if invoice_header.get("total") is not None else None
    needs_human = (decision != "pay") or (amount is not None and amount > APPROVAL_AMOUNT_THRESHOLD)

    return ExpectedPolicyVerdict(
        decision=decision,
        reason_code=main_reason,
        other_reasons=other_reasons,
        needs_human=needs_human,
        amount=amount,
        required_citations=list(dict.fromkeys(c for c in required_cites if c)),
    )


def load_result_schema(data_dir: Path | None = None) -> dict[str, Any]:
    root = data_dir or get_data_dir()
    schema_path = root / "schema" / "result.schema.json"
    return json.loads(schema_path.read_text(encoding="utf-8"))


def validate_result_against_schema(result_dict: dict[str, Any], data_dir: Path | None = None) -> list[str]:
    """Validate result dict against DATA_DIR/schema/result.schema.json."""
    try:
        schema = load_result_schema(data_dir)
    except OSError as exc:
        return [f"Could not load result.schema.json: {exc}"]
    validator = jsonschema.Draft202012Validator(schema)
    return [f"{list(err.path)}: {err.message}" for err in validator.iter_errors(result_dict)]


def validate_arbiter_decision(
    result_dict: dict[str, Any],
    expected: ExpectedPolicyVerdict,
) -> list[str]:
    """Verify the Arbiter's decision against AP-POL precedence, approval gate, and citations."""
    errors: list[str] = []

    if result_dict.get("decision") != expected.decision:
        errors.append(
            f"decision mismatch: got '{result_dict.get('decision')}', expected '{expected.decision}' "
            f"for reason_code '{expected.reason_code}'."
        )
    if result_dict.get("reason_code") != expected.reason_code:
        errors.append(
            f"reason_code mismatch: got '{result_dict.get('reason_code')}', expected '{expected.reason_code}' "
            f"per AP-POL 7.1 precedence."
        )
    if bool(result_dict.get("needs_human")) != expected.needs_human:
        errors.append(
            f"needs_human mismatch: got {result_dict.get('needs_human')}, expected {expected.needs_human} "
            f"per AP-POL 8.1/8.2."
        )
    if expected.amount is not None:
        got_amt = result_dict.get("amount")
        if got_amt is None or abs(float(got_amt) - expected.amount) > 1.0:
            errors.append(f"amount mismatch: got {got_amt}, expected {expected.amount:.2f}.")

    got_cites = set(result_dict.get("citations") or [])
    missing_cites = [c for c in expected.required_citations if c not in got_cites]
    if missing_cites:
        errors.append(f"missing required evidence citations: {missing_cites}.")

    schema_errors = validate_result_against_schema(result_dict)
    errors.extend(schema_errors)
    return errors
