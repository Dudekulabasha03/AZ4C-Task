"""Mock ERP and vendor outbox writers for UC1: Invoice Exception Desk.

Per USE_CASE.md and AP-POL 9.1:
- Always appends the finalized decision to mock_system/erp_payment_status.jsonl.
- Writes mock_system/outbox/<invoice_id>.md ONLY when decision == 'hold'.
  Escalations are internal and are NEVER emailed to the vendor.
- Nothing is written while a run is paused or if a human rejects it.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_mock_system_dir


def _build_fallback_hold_email(result: dict[str, Any]) -> str:
    invoice_id = result.get("invoice_id") or result.get("case_id") or "UNKNOWN"
    reason = result.get("reason_code", "HOLD")
    other = result.get("other_reasons") or []
    issue_lines = [ln for ln in (result.get("lines") or []) if ln.get("status") != "OK"]

    lines_md = ""
    if issue_lines:
        rows = [
            "| Line ID | Item | Qty Inv / Rec | Unit Price / Ref | GST Inv / Exp | Issues |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for ln in issue_lines:
            rows.append(
                f"| {ln.get('line_id')} | {ln.get('item_code')} | "
                f"{ln.get('qty_invoiced')} / {ln.get('qty_received')} | "
                f"₹{ln.get('unit_price')} / ₹{ln.get('ref_price')} | "
                f"{ln.get('gst_rate_invoiced')}% / {ln.get('gst_rate_expected')}% | "
                f"{', '.join(ln.get('issues') or [])} |"
            )
        lines_md = "\n".join(rows) + "\n"

    extra = f" (additional: {', '.join(other)})" if other else ""
    return (
        f"**Subject:** Invoice {invoice_id} placed on hold — {reason}\n\n"
        f"Dear Accounts Team,\n\n"
        f"Your invoice **{invoice_id}** has been placed on hold due to **{reason}**{extra}.\n\n"
        f"{lines_md}\n"
        "Please share the required supporting document (credit note, corrected tax invoice, "
        "or proof of delivery) so we can process payment.\n\n"
        "Regards,\nAccounts Payable Team\nKestrel Auto Components Pvt Ltd\n"
    )


def commit_decision(
    result: dict[str, Any],
    hold_email_draft: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Write the finalized/approved decision to mock_system/ and return written paths."""
    mock_dir = get_mock_system_dir()
    mock_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    invoice_id = str(result.get("invoice_id") or "")
    decision = str(result.get("decision") or "")
    status_map = {"pay": "approved_for_payment", "hold": "on_hold", "escalate": "escalated"}
    record = {
        "invoice_id": invoice_id,
        "case_id": result.get("case_id"),
        "run_id": result.get("run_id"),
        "status": status_map.get(decision, decision),
        "decision": decision,
        "reason_code": result.get("reason_code"),
        "other_reasons": result.get("other_reasons", []),
        "amount": result.get("amount"),
        "approval_status": result.get("approval_status", "approved"),
        "trace_id": result.get("trace_id"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    erp_path: Path = mock_dir / "erp_payment_status.jsonl"
    with erp_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    written["erp_status"] = str(erp_path)

    # AP-POL 9.1: Email vendor ONLY when decision is 'hold'.
    if decision == "hold" and invoice_id:
        outbox_dir = mock_dir / "outbox"
        outbox_dir.mkdir(parents=True, exist_ok=True)
        outbox_path = outbox_dir / f"{invoice_id}.md"
        if hold_email_draft and hold_email_draft.get("body_markdown"):
            header = (
                f"**To:** {hold_email_draft.get('to_vendor', 'Vendor Accounts Team')}\n"
                f"**Subject:** {hold_email_draft.get('subject', f'Invoice {invoice_id} on hold')}\n\n"
            )
            body = header + str(hold_email_draft["body_markdown"]).strip() + "\n"
        else:
            body = _build_fallback_hold_email(result)
        outbox_path.write_text(body, encoding="utf-8")
        written["outbox_email"] = str(outbox_path)

    return written
