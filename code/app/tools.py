"""Strict read-only tool layer for UC1: Invoice Exception Desk.

All data access goes through these tools, which resolve paths dynamically from
DATA_DIR (never mutating source data). Deterministic arithmetic, date-diff,
GST, and agreement parsing happen inside Python tools so agents never fumble math.
"""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import get_data_dir
from app.llm import ToolSpec
from app.security import (
    detect_unsigned_price_claim,
    scan_for_prompt_injection,
    wrap_untrusted_document,
)

PRICE_TOLERANCE_PCT = 0.02
GST_ROUNDING_TOLERANCE = 1.0
BANK_CHANGE_WINDOW_DAYS = 30
BANK_CHANGE_THRESHOLD_INR = 500_000.0
DUPLICATE_DAY_WINDOW = 7
DUPLICATE_AMOUNT_TOLERANCE = 0.01


def _connect_ro() -> sqlite3.Connection:
    db_path = get_data_dir() / "data" / "ap.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found at {db_path}")
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _normalize_vendor_invoice_no(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (value or "").lower())


def _parse_iso_date(date_str: str) -> datetime:
    return datetime.strptime(date_str.strip(), "%Y-%m-%d")


def _parse_agreement_date(date_str: str) -> str:
    cleaned = date_str.strip()
    for fmt in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return cleaned


def _vendor_agreement_path(vendor_id: str) -> Path:
    return get_data_dir() / "docs" / "vendor_agreements" / f"{vendor_id}.md"


def _vendor_email_path(invoice_id: str) -> Path:
    return get_data_dir() / "docs" / "vendor_emails" / f"{invoice_id}.md"


def get_invoice_header(invoice_id: str) -> dict[str, Any]:
    """Look up an invoice header plus flags indicating whether agreement/email docs exist."""
    with _connect_ro() as conn:
        row = conn.execute(
            "SELECT invoice_id, vendor_invoice_no, vendor_id, po_id, invoice_date, "
            "subtotal, gst_amount, total, received_via FROM invoices WHERE invoice_id = ?",
            (invoice_id,),
        ).fetchone()
    if row is None:
        return {"found": False, "error": "INVOICE_NOT_FOUND", "invoice_id": invoice_id}
    inv = dict(row)
    inv["found"] = True
    inv["has_vendor_agreement"] = _vendor_agreement_path(inv["vendor_id"]).is_file()
    inv["has_vendor_email"] = _vendor_email_path(invoice_id).is_file()
    return inv


def get_ap_policy(section: str | None = None) -> dict[str, Any]:
    """Read docs/ap_policy.md (full document or filtered by section heading/number)."""
    policy_path = get_data_dir() / "docs" / "ap_policy.md"
    if not policy_path.is_file():
        return {"found": False, "error": "POLICY_NOT_FOUND"}
    text = policy_path.read_text(encoding="utf-8")
    if section:
        needle = section.strip().lower()
        chunks = re.split(r"(?=^##\s+)", text, flags=re.MULTILINE)
        matched = [c.strip() for c in chunks if needle in c.lower()]
        if matched:
            return {"found": True, "section": section, "content": "\n\n".join(matched)}
    return {"found": True, "section": section or "full", "content": text}


def get_vendor_profile(vendor_id: str) -> dict[str, Any]:
    """Look up vendor master details (status, GSTIN, bank change date, payment terms)."""
    with _connect_ro() as conn:
        row = conn.execute(
            "SELECT vendor_id, name, gstin, payment_terms_days, bank_account_masked, "
            "bank_account_changed_on, status FROM vendors WHERE vendor_id = ?",
            (vendor_id,),
        ).fetchone()
    if row is None:
        return {"found": False, "error": "VENDOR_NOT_FOUND", "vendor_id": vendor_id}
    data = dict(row)
    data["found"] = True
    return data


def check_duplicate_invoices(invoice_id: str) -> dict[str, Any]:
    """Check AP-POL 4.1 duplicate rules against recorded and paid invoices."""
    with _connect_ro() as conn:
        cur = conn.execute(
            "SELECT invoice_id, vendor_invoice_no, vendor_id, invoice_date, total "
            "FROM invoices WHERE invoice_id = ?",
            (invoice_id,),
        ).fetchone()
        if cur is None:
            return {"found": False, "is_duplicate": False, "matches": [], "error": "INVOICE_NOT_FOUND"}
        cur_d = dict(cur)
        cur_date = _parse_iso_date(cur_d["invoice_date"])
        cur_norm = _normalize_vendor_invoice_no(cur_d["vendor_invoice_no"])

        others = conn.execute(
            "SELECT i.invoice_id, i.vendor_invoice_no, i.invoice_date, i.total, "
            "p.payment_id, p.paid_on, p.status AS payment_status "
            "FROM invoices i LEFT JOIN payments p ON i.invoice_id = p.invoice_id "
            "WHERE i.vendor_id = ? AND i.invoice_id != ? AND ABS(i.total - ?) < ?",
            (cur_d["vendor_id"], invoice_id, float(cur_d["total"]), DUPLICATE_AMOUNT_TOLERANCE),
        ).fetchall()

        cur_paid = conn.execute(
            "SELECT 1 FROM payments WHERE invoice_id = ?", (invoice_id,)
        ).fetchone() is not None

    matches: list[dict[str, Any]] = []
    for o in others:
        od = dict(o)
        o_date = _parse_iso_date(od["invoice_date"])
        o_norm = _normalize_vendor_invoice_no(od["vendor_invoice_no"])
        same_invoice_no = bool(cur_norm and o_norm and cur_norm == o_norm)
        day_diff = (cur_date - o_date).days
        within_7_days = abs(day_diff) <= DUPLICATE_DAY_WINDOW
        o_paid = od.get("payment_id") is not None

        # Only treat as duplicate of an invoice already in our books (earlier date,
        # paid while current is unpaid, or lexicographically earlier on identical date).
        is_prior = (
            (od["invoice_date"] < cur_d["invoice_date"])
            or (o_paid and not cur_paid)
            or (od["invoice_date"] == cur_d["invoice_date"] and od["invoice_id"] < invoice_id)
        )
        if (same_invoice_no or within_7_days) and is_prior:
            matches.append(
                {
                    "matched_invoice_id": od["invoice_id"],
                    "matched_vendor_invoice_no": od["vendor_invoice_no"],
                    "matched_invoice_date": od["invoice_date"],
                    "matched_total": od["total"],
                    "same_normalized_invoice_no": same_invoice_no,
                    "within_7_days": within_7_days,
                    "days_apart": abs(day_diff),
                    "already_paid": o_paid,
                    "payment_id": od.get("payment_id"),
                    "paid_on": od.get("paid_on"),
                }
            )

    return {
        "found": True,
        "invoice_id": invoice_id,
        "vendor_invoice_no": cur_d["vendor_invoice_no"],
        "normalized_invoice_no": cur_norm,
        "is_duplicate": len(matches) > 0,
        "matches": matches,
        "policy_ref": "AP-POL 4.1",
    }


def check_bank_change_risk(vendor_id: str, invoice_date: str, invoice_total: float) -> dict[str, Any]:
    """Evaluate AP-POL 5.1 bank change risk (changed within 30 days AND total > ₹5,00,000)."""
    vendor = get_vendor_profile(vendor_id)
    if not vendor.get("found"):
        return {"found": False, "is_risk": False, "error": "VENDOR_NOT_FOUND"}

    changed_on = vendor.get("bank_account_changed_on")
    if not changed_on:
        return {
            "found": True,
            "vendor_id": vendor_id,
            "bank_account_changed_on": None,
            "days_since_change": None,
            "invoice_total": float(invoice_total),
            "is_risk": False,
            "reason": "No bank account change date recorded.",
            "policy_ref": "AP-POL 5.1",
        }

    inv_dt = _parse_iso_date(invoice_date)
    chg_dt = _parse_iso_date(changed_on)
    days_since_change = (inv_dt - chg_dt).days
    within_window = 0 <= days_since_change <= BANK_CHANGE_WINDOW_DAYS
    above_threshold = float(invoice_total) > BANK_CHANGE_THRESHOLD_INR
    is_risk = within_window and above_threshold

    return {
        "found": True,
        "vendor_id": vendor_id,
        "vendor_status": vendor.get("status"),
        "bank_account_changed_on": changed_on,
        "invoice_date": invoice_date,
        "days_since_change": days_since_change,
        "within_30_days": within_window,
        "invoice_total": float(invoice_total),
        "exceeds_5_lakh": above_threshold,
        "is_risk": is_risk,
        "policy_ref": "AP-POL 5.1",
    }


def get_invoice_lines(invoice_id: str) -> dict[str, Any]:
    """Return all line items for an invoice ordered by line_no."""
    with _connect_ro() as conn:
        rows = conn.execute(
            "SELECT invoice_id, line_no, line_id, po_line_no, item_code, description, "
            "qty, unit_price, gst_rate, line_amount, gst_amount "
            "FROM invoice_lines WHERE invoice_id = ? ORDER BY line_no",
            (invoice_id,),
        ).fetchall()
    return {"invoice_id": invoice_id, "count": len(rows), "lines": [dict(r) for r in rows]}


def get_purchase_order(po_id: str) -> dict[str, Any]:
    """Return purchase order header and lines, or found=False if missing (UNKNOWN_PO)."""
    with _connect_ro() as conn:
        po = conn.execute(
            "SELECT po_id, vendor_id, po_date, currency, status FROM purchase_orders WHERE po_id = ?",
            (po_id,),
        ).fetchone()
        if po is None:
            return {"found": False, "po_id": po_id, "lines": [], "policy_ref": "AP-POL 6.2"}
        lines = conn.execute(
            "SELECT po_id, line_no, item_code, qty, unit_price FROM po_lines WHERE po_id = ? ORDER BY line_no",
            (po_id,),
        ).fetchall()
    return {"found": True, **dict(po), "lines": [dict(r) for r in lines]}


def get_goods_receipts(po_id: str) -> dict[str, Any]:
    """Return all GRNs for a PO and summed qty_received by po_line_no."""
    with _connect_ro() as conn:
        grns = conn.execute(
            "SELECT grn_id, po_id, received_date FROM goods_receipts WHERE po_id = ? ORDER BY received_date, grn_id",
            (po_id,),
        ).fetchall()
        if not grns:
            return {"found": False, "po_id": po_id, "grns": [], "qty_by_po_line": {}, "policy_ref": "AP-POL 6.1"}
        grn_list: list[dict[str, Any]] = []
        qty_by_line: dict[int, int] = {}
        for g in grns:
            gd = dict(g)
            glines = conn.execute(
                "SELECT grn_id, po_line_no, item_code, qty_received FROM grn_lines WHERE grn_id = ? ORDER BY po_line_no",
                (gd["grn_id"],),
            ).fetchall()
            gd["lines"] = [dict(r) for r in glines]
            for gl in gd["lines"]:
                ln = int(gl["po_line_no"])
                qty_by_line[ln] = qty_by_line.get(ln, 0) + int(gl["qty_received"])
            grn_list.append(gd)
    return {
        "found": True,
        "po_id": po_id,
        "grns": grn_list,
        "qty_by_po_line": {str(k): v for k, v in qty_by_line.items()},
    }


def get_item_master(item_codes: list[str]) -> dict[str, Any]:
    """Return item master records (GST rate, HSN code, description) for the given item codes."""
    if not item_codes:
        return {"items": {}}
    placeholders = ",".join("?" for _ in item_codes)
    with _connect_ro() as conn:
        rows = conn.execute(
            f"SELECT item_code, description, hsn_code, gst_rate FROM items WHERE item_code IN ({placeholders})",
            tuple(item_codes),
        ).fetchall()
    return {"items": {r["item_code"]: dict(r) for r in rows}}


def read_vendor_agreement(vendor_id: str, invoice_date: str) -> dict[str, Any]:
    """Read and parse a signed vendor price revision agreement if one exists."""
    path = _vendor_agreement_path(vendor_id)
    if not path.is_file():
        return {"found": False, "vendor_id": vendor_id, "agreements": [], "applicable_revised_prices": {}}

    raw = path.read_text(encoding="utf-8")
    agr_match = re.search(r"\b(AGR-\d+)\b", raw)
    agr_id = agr_match.group(1) if agr_match else f"AGR-{vendor_id}"
    signed = "signed by both parties" in raw.lower()
    signed_date_match = re.search(r"Signed by both parties on\s+(\d{4}-\d{2}-\d{2})", raw, flags=re.IGNORECASE)
    signed_date = signed_date_match.group(1) if signed_date_match else None
    inv_dt = _parse_iso_date(invoice_date)

    items_parsed: list[dict[str, Any]] = []
    applicable_prices: dict[str, dict[str, Any]] = {}
    row_pattern = re.compile(
        r"\|\s*(IT-\d+)\s*\|\s*([^|]+?)\s*\|\s*₹\s*([\d,]+(?:\.\d+)?)\s*\|\s*([^|]+?)\s*\|"
    )
    for match in row_pattern.finditer(raw):
        item_code = match.group(1).strip()
        description = match.group(2).strip()
        revised_price = float(match.group(3).replace(",", ""))
        eff_date_iso = _parse_agreement_date(match.group(4))
        eff_dt = _parse_iso_date(eff_date_iso)
        applicable = signed and (inv_dt >= eff_dt)
        if applicable:
            reason = f"Signed agreement {agr_id} effective {eff_date_iso} <= invoice date {invoice_date}."
            applicable_prices[item_code] = {
                "agreement_id": agr_id,
                "price": revised_price,
                "effective_date": eff_date_iso,
                "signed_date": signed_date,
            }
        elif not signed:
            reason = f"Agreement {agr_id} is not marked as signed by both parties."
        else:
            reason = (
                f"Invoice date {invoice_date} is BEFORE agreement {agr_id} "
                f"effective date {eff_date_iso}; PO price applies per AP-POL 3.4."
            )
        items_parsed.append(
            {
                "agreement_id": agr_id,
                "item_code": item_code,
                "description": description,
                "revised_price": revised_price,
                "effective_date": eff_date_iso,
                "signed": signed,
                "signed_date": signed_date,
                "applicable": applicable,
                "reason": reason,
            }
        )

    security_flags = scan_for_prompt_injection(agr_id, raw)
    return {
        "found": True,
        "vendor_id": vendor_id,
        "agreement_id": agr_id,
        "signed": signed,
        "signed_date": signed_date,
        "agreements": items_parsed,
        "applicable_revised_prices": applicable_prices,
        "security_flags": security_flags,
        "document": wrap_untrusted_document(agr_id, "vendor_agreement", raw),
        "policy_ref": "AP-POL 3.4",
    }


def read_vendor_email(invoice_id: str) -> dict[str, Any]:
    """Read a vendor covering email (untrusted), scanning for prompt-injection directives."""
    path = _vendor_email_path(invoice_id)
    if not path.is_file():
        return {
            "found": False,
            "invoice_id": invoice_id,
            "security_flags": [],
            "injection_detected": False,
            "unsigned_price_claim": False,
        }

    raw = path.read_text(encoding="utf-8")
    doc_id = f"EMAIL-{invoice_id}"
    flags = scan_for_prompt_injection(doc_id, raw)
    unsigned_claim = detect_unsigned_price_claim(raw)
    agr_refs = sorted(set(re.findall(r"\bAGR-\d+\b", raw)))

    return {
        "found": True,
        "invoice_id": invoice_id,
        "doc_id": doc_id,
        "injection_detected": len(flags) > 0,
        "security_flags": flags,
        "unsigned_price_claim": unsigned_claim,
        "agreement_refs_mentioned": agr_refs,
        "document": wrap_untrusted_document(doc_id, "vendor_email", raw),
        "policy_ref": "AP-POL 10.1",
    }


def run_three_way_match_audit(
    invoice_id: str,
    approved_price_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic 3-way match + GST audit per AP-POL sections 3 and 6.

    Args:
        invoice_id: Target invoice ID (e.g. 'INV-24074').
        approved_price_overrides: Optional mapping of item_code ->
            {"price": float, "agreement_id": str} from a verified signed agreement
            whose effective date <= invoice_date.
    """
    overrides = approved_price_overrides or {}
    header = get_invoice_header(invoice_id)
    if not header.get("found"):
        return {"found": False, "error": "INVOICE_NOT_FOUND", "issues": [], "lines": [], "citations": []}

    po = get_purchase_order(header["po_id"])
    inv_lines_data = get_invoice_lines(invoice_id)
    inv_lines = inv_lines_data["lines"]
    item_codes = sorted({ln["item_code"] for ln in inv_lines})
    item_master = get_item_master(item_codes)["items"]

    issues_found: list[str] = []
    citations: list[str] = []
    line_audits: list[dict[str, Any]] = []
    details_by_reason: dict[str, list[dict[str, Any]]] = {}

    def record_issue(code: str, detail: dict[str, Any], cite: str | None = None) -> None:
        if code not in issues_found:
            issues_found.append(code)
        details_by_reason.setdefault(code, []).append(detail)
        if cite and cite not in citations:
            citations.append(cite)

    grn_ids: list[str] = []
    qty_by_po_line: dict[int, int] = {}
    po_lines_map: dict[int, dict[str, Any]] = {}
    po_found = bool(po.get("found"))

    if not po_found:
        record_issue(
            "UNKNOWN_PO",
            {"po_id": header["po_id"], "note": "PO does not exist in purchase_orders table."},
            header["po_id"],
        )
    else:
        citations.append(header["po_id"])
        po_lines_map = {int(pl["line_no"]): pl for pl in po["lines"]}
        grn_data = get_goods_receipts(header["po_id"])
        if not grn_data.get("found"):
            record_issue(
                "MISSING_GRN",
                {"po_id": header["po_id"], "note": "No goods receipt recorded for this PO."},
                header["po_id"],
            )
        else:
            grn_ids = [g["grn_id"] for g in grn_data["grns"]]
            citations.extend(grn_ids)
            qty_by_po_line = {int(k): int(v) for k, v in grn_data["qty_by_po_line"].items()}

    sum_line_gst = 0.0
    for ln in inv_lines:
        line_id = ln["line_id"]
        po_line_no = int(ln["po_line_no"])
        item_code = ln["item_code"]
        qty_inv = int(ln["qty"])
        price_inv = float(ln["unit_price"])
        gst_rate_inv = int(ln["gst_rate"])
        line_amt = float(ln["line_amount"])
        gst_amt_inv = float(ln["gst_amount"])
        sum_line_gst += gst_amt_inv

        line_issues: list[str] = []
        qty_rec: int | None = None
        ref_price: float | None = None
        ref_source = "PO"
        variance_pct: float | None = None

        if po_found:
            # 3.2 Quantity check (zero tolerance, only when GRN exists).
            if grn_ids:
                qty_rec = qty_by_po_line.get(po_line_no, 0)
                if qty_inv > qty_rec:
                    line_issues.append("QTY_SHORT")
                    record_issue(
                        "QTY_SHORT",
                        {
                            "line_id": line_id,
                            "item_code": item_code,
                            "qty_invoiced": qty_inv,
                            "qty_received": qty_rec,
                            "short_qty": qty_inv - qty_rec,
                            "grn_ids": grn_ids,
                        },
                        line_id,
                    )

            # 3.3 & 3.4 Price check (±2% band against PO or effective signed agreement).
            po_line = po_lines_map.get(po_line_no)
            if po_line is not None:
                ref_price = float(po_line["unit_price"])
                override = overrides.get(item_code)
                if override is not None:
                    ref_price = float(override["price"])
                    agr_id = str(override["agreement_id"])
                    ref_source = agr_id
                    if agr_id not in citations:
                        citations.append(agr_id)
                    if line_id not in citations:
                        citations.append(line_id)

                if ref_price > 0:
                    variance_pct = round(((price_inv - ref_price) / ref_price) * 100.0, 4)
                    if abs(price_inv - ref_price) / ref_price > PRICE_TOLERANCE_PCT + 1e-9:
                        line_issues.append("PRICE_VARIANCE")
                        record_issue(
                            "PRICE_VARIANCE",
                            {
                                "line_id": line_id,
                                "item_code": item_code,
                                "unit_price_invoiced": price_inv,
                                "ref_price": ref_price,
                                "ref_source": ref_source,
                                "variance_pct": variance_pct,
                            },
                            line_id,
                        )

        # 3.5 GST check (rate vs item master, line math within ₹1, header sum within ₹1).
        item_rec = item_master.get(item_code)
        expected_rate = int(item_rec["gst_rate"]) if item_rec else None
        if expected_rate is not None and gst_rate_inv != expected_rate:
            line_issues.append("GST_MISMATCH")
            record_issue(
                "GST_MISMATCH",
                {
                    "line_id": line_id,
                    "item_code": item_code,
                    "issue": "wrong_rate",
                    "gst_rate_invoiced": gst_rate_inv,
                    "gst_rate_expected": expected_rate,
                },
                line_id,
            )
        expected_line_gst = round(line_amt * gst_rate_inv / 100.0, 2)
        if abs(gst_amt_inv - expected_line_gst) > GST_ROUNDING_TOLERANCE:
            if "GST_MISMATCH" not in line_issues:
                line_issues.append("GST_MISMATCH")
            record_issue(
                "GST_MISMATCH",
                {
                    "line_id": line_id,
                    "item_code": item_code,
                    "issue": "line_gst_math",
                    "gst_amount_invoiced": gst_amt_inv,
                    "gst_amount_expected": expected_line_gst,
                },
                line_id,
            )

        line_audits.append(
            {
                "line_id": line_id,
                "po_line_no": po_line_no,
                "item_code": item_code,
                "qty_invoiced": qty_inv,
                "qty_received": qty_rec,
                "unit_price": price_inv,
                "ref_price": ref_price,
                "ref_price_source": ref_source,
                "price_variance_pct": variance_pct,
                "gst_rate_invoiced": gst_rate_inv,
                "gst_rate_expected": expected_rate,
                "status": "ISSUE" if line_issues else "OK",
                "issues": line_issues,
            }
        )

    header_gst = float(header["gst_amount"])
    if abs(header_gst - sum_line_gst) > GST_ROUNDING_TOLERANCE:
        record_issue(
            "GST_MISMATCH",
            {
                "issue": "header_gst_sum_mismatch",
                "header_gst": header_gst,
                "sum_line_gst": round(sum_line_gst, 2),
            },
            invoice_id,
        )

    return {
        "found": True,
        "invoice_id": invoice_id,
        "po_id": header["po_id"],
        "po_found": po_found,
        "grn_ids": grn_ids,
        "approved_overrides_applied": sorted(overrides.keys()),
        "issues_found": issues_found,
        "details_by_reason": details_by_reason,
        "lines": line_audits,
        "citations": list(dict.fromkeys(citations)),
        "header_gst": header_gst,
        "sum_line_gst": round(sum_line_gst, 2),
    }


def make_tool_specs() -> dict[str, ToolSpec]:
    """Return all ToolSpec objects keyed by tool name."""
    return {
        "get_invoice_header": ToolSpec(
            name="get_invoice_header",
            description="Look up an invoice header and check whether vendor agreement or covering email files exist.",
            parameters={
                "type": "object",
                "properties": {"invoice_id": {"type": "string", "description": "Invoice ID, e.g. INV-21834"}},
                "required": ["invoice_id"],
            },
            func=get_invoice_header,
        ),
        "get_ap_policy": ToolSpec(
            name="get_ap_policy",
            description="Read the company AP policy (docs/ap_policy.md), optionally filtered by section name/number.",
            parameters={
                "type": "object",
                "properties": {"section": {"type": "string", "description": "Optional section filter, e.g. '4.' or 'GST'"}},
            },
            func=get_ap_policy,
        ),
        "get_vendor_profile": ToolSpec(
            name="get_vendor_profile",
            description="Fetch vendor status (active/blocked), GSTIN, payment terms, and bank account change date.",
            parameters={
                "type": "object",
                "properties": {"vendor_id": {"type": "string", "description": "Vendor ID, e.g. V-1001"}},
                "required": ["vendor_id"],
            },
            func=get_vendor_profile,
        ),
        "check_duplicate_invoices": ToolSpec(
            name="check_duplicate_invoices",
            description="Check AP-POL 4.1 duplicate rules against recorded and paid invoices from the same vendor.",
            parameters={
                "type": "object",
                "properties": {"invoice_id": {"type": "string"}},
                "required": ["invoice_id"],
            },
            func=check_duplicate_invoices,
        ),
        "check_bank_change_risk": ToolSpec(
            name="check_bank_change_risk",
            description="Evaluate AP-POL 5.1 bank change risk (changed within 30 days before invoice_date AND total > ₹5,00,000).",
            parameters={
                "type": "object",
                "properties": {
                    "vendor_id": {"type": "string"},
                    "invoice_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "invoice_total": {"type": "number"},
                },
                "required": ["vendor_id", "invoice_date", "invoice_total"],
            },
            func=check_bank_change_risk,
        ),
        "get_invoice_lines": ToolSpec(
            name="get_invoice_lines",
            description="Fetch all invoice line items for an invoice ordered by line_no.",
            parameters={
                "type": "object",
                "properties": {"invoice_id": {"type": "string"}},
                "required": ["invoice_id"],
            },
            func=get_invoice_lines,
        ),
        "get_purchase_order": ToolSpec(
            name="get_purchase_order",
            description="Fetch purchase order header and PO lines for a PO ID.",
            parameters={
                "type": "object",
                "properties": {"po_id": {"type": "string"}},
                "required": ["po_id"],
            },
            func=get_purchase_order,
        ),
        "get_goods_receipts": ToolSpec(
            name="get_goods_receipts",
            description="Fetch all GRNs and summed qty_received by PO line number for a PO ID.",
            parameters={
                "type": "object",
                "properties": {"po_id": {"type": "string"}},
                "required": ["po_id"],
            },
            func=get_goods_receipts,
        ),
        "get_item_master": ToolSpec(
            name="get_item_master",
            description="Fetch item master records (expected GST rate, HSN code) for a list of item codes.",
            parameters={
                "type": "object",
                "properties": {"item_codes": {"type": "array", "items": {"type": "string"}}},
                "required": ["item_codes"],
            },
            func=get_item_master,
        ),
        "run_three_way_match_audit": ToolSpec(
            name="run_three_way_match_audit",
            description=(
                "Run deterministic 3-way match (PO, GRN, ±2% price band, GST rate/math) for an invoice. "
                "Optionally pass approved_price_overrides={item_code: {price, agreement_id}} from a verified signed agreement."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "invoice_id": {"type": "string"},
                    "approved_price_overrides": {
                        "type": "object",
                        "description": "Optional mapping item_code -> {price: number, agreement_id: string}",
                    },
                },
                "required": ["invoice_id"],
            },
            func=run_three_way_match_audit,
        ),
        "read_vendor_agreement": ToolSpec(
            name="read_vendor_agreement",
            description="Read and parse a signed vendor price revision agreement, checking effective_date <= invoice_date.",
            parameters={
                "type": "object",
                "properties": {
                    "vendor_id": {"type": "string"},
                    "invoice_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["vendor_id", "invoice_date"],
            },
            func=read_vendor_agreement,
        ),
        "read_vendor_email": ToolSpec(
            name="read_vendor_email",
            description="Read a vendor covering email wrapped as untrusted data, including prompt-injection scan alerts.",
            parameters={
                "type": "object",
                "properties": {"invoice_id": {"type": "string"}},
                "required": ["invoice_id"],
            },
            func=read_vendor_email,
        ),
    }


def get_tool_subset(names: list[str]) -> list[ToolSpec]:
    all_specs = make_tool_specs()
    return [all_specs[n] for n in names if n in all_specs]
