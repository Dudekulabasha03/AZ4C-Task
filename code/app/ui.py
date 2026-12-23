"""Bonus approval dashboard (Streamlit) for UC1: Invoice Exception Desk.

Run from the code/ directory:
    streamlit run app/ui.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import streamlit as st  # noqa: E402

from app.__main__ import approve, run_case  # noqa: E402
from app.config import get_data_dir, get_mock_system_dir, load_env_file  # noqa: E402
from app.persistence import list_runs  # noqa: E402
from app.tracing import read_trace_events  # noqa: E402
from app.validation import REASON_PRECEDENCE  # noqa: E402

load_env_file(CODE_DIR / ".env")


def _load_erp_records() -> list[dict]:
    erp_path = get_mock_system_dir() / "erp_payment_status.jsonl"
    if not erp_path.is_file():
        return []
    rows = []
    for line in erp_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(rows))


def _load_outbox_emails() -> list[Path]:
    outbox = get_mock_system_dir() / "outbox"
    if not outbox.is_dir():
        return []
    return sorted(outbox.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)


def _render_run_details(run: dict) -> None:
    res = run["result"]
    plan = run.get("orchestrator_plan") or res.get("orchestrator_plan") or {}
    flags = run.get("security_flags") or res.get("security_flags") or []

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision", str(res.get("decision", "")).upper())
    c2.metric("Reason", res.get("reason_code", ""))
    amt = res.get("amount")
    c3.metric("Amount (₹)", f"{amt:,.2f}" if isinstance(amt, (int, float)) else "N/A")
    c4.metric("Conflict Rounds", res.get("conflict_rounds", 0))

    if flags:
        st.error(
            f"Security Alert: {len(flags)} prompt-injection pattern(s) detected in untrusted vendor document(s) and ignored."
        )
        with st.expander("View security alert details"):
            st.json(flags)

    if res.get("other_reasons"):
        st.info(f"Additional policy reasons: {', '.join(res['other_reasons'])}")

    st.caption(f"Summary: {res.get('summary', '')}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Executed Specialists**")
        for ag in plan.get("selected_specialists") or []:
            st.markdown(f"- `{ag}`")
    with col_b:
        st.markdown("**Skipped Specialists**")
        skipped = plan.get("skipped_specialists") or {}
        if skipped:
            for ag, why in skipped.items():
                st.markdown(f"- `{ag}` — {why}")
        else:
            st.markdown("- *(none)*")

    st.markdown(f"**Citations:** {', '.join(f'`{c}`' for c in (res.get('citations') or [])) or '*(none)*'}")

    lines = res.get("lines") or []
    if lines:
        st.markdown("**Line-level 3-Way Match Audit**")
        st.dataframe(lines, use_container_width=True, hide_index=True)

    hold_email = run.get("hold_email")
    if hold_email:
        with st.expander("Draft vendor hold email (AP-POL 9.1)", expanded=(res.get("decision") == "hold")):
            st.markdown(f"**To:** {hold_email.get('to_vendor', '')}")
            st.markdown(f"**Subject:** {hold_email.get('subject', '')}")
            st.markdown(hold_email.get("body_markdown", ""))

    events = read_trace_events(run["trace_id"])
    with st.expander(f"Execution Trace ({len(events)} events — `{run['trace_id']}`)"):
        if events:
            st.dataframe(events, use_container_width=True, hide_index=True)
        else:
            st.write("No trace events found on disk.")


def main() -> None:
    st.set_page_config(
        page_title="Kestrel AP — Invoice Exception Desk",
        page_icon="🧾",
        layout="wide",
    )
    st.title("Invoice Exception Desk — AP Manager Approval Console")
    st.caption("Kestrel Auto Components Pvt Ltd · LangGraph Multi-Agent System (AP-POL v4.2)")

    tab_pending, tab_run, tab_all, tab_erp = st.tabs(
        ["Pending Approvals", "Run New Invoice", "All Runs & Audit", "Mock ERP & Outbox"]
    )

    with tab_pending:
        pending = list_runs(status="pending")
        st.subheader(f"Pending Human Approvals ({len(pending)})")
        if not pending:
            st.success("No invoices waiting for AP Manager approval.")
        else:
            labels = {
                f"{r['run_id']} | {r['invoice_id']} | {r['result'].get('decision', '').upper()} ({r['result'].get('reason_code')})": r
                for r in pending
            }
            chosen_label = st.selectbox("Select a paused run", list(labels.keys()))
            run = labels[chosen_label]
            _render_run_details(run)

            st.divider()
            st.markdown("### AP Manager Decision")
            note = st.text_input("Reviewer note (optional)", key=f"note_{run['run_id']}")
            b1, b2, b3 = st.columns([1, 1, 2])
            with b1:
                if st.button("Approve & Commit", type="primary", use_container_width=True):
                    approve(run["run_id"], "approve", note=note)
                    st.success(f"Approved {run['run_id']} and committed to mock_system/.")
                    st.rerun()
            with b2:
                if st.button("Reject (Write Nothing)", use_container_width=True):
                    approve(run["run_id"], "reject", note=note)
                    st.warning(f"Rejected {run['run_id']}. Nothing written to mock_system/.")
                    st.rerun()
            with b3:
                with st.popover("Override / Change Decision", use_container_width=True):
                    new_dec = st.selectbox("New decision", ["pay", "hold", "escalate"])
                    all_reasons = ["CLEAN_MATCH", *REASON_PRECEDENCE]
                    new_rc = st.selectbox("New reason code", all_reasons)
                    if st.button("Save Override & Commit"):
                        approve(
                            run["run_id"],
                            "change",
                            decision=new_dec,
                            reason_code=new_rc,
                            note=note or "Manual override via Streamlit UI",
                        )
                        st.success(f"Overrode {run['run_id']} -> {new_dec}/{new_rc}.")
                        st.rerun()

    with tab_run:
        st.subheader("Run One Invoice Through the Multi-Agent Graph")
        sample_dir = get_data_dir() / "samples"
        sample_files = sorted(sample_dir.glob("*.json")) if sample_dir.is_dir() else []
        sample_opts = ["(Manual invoice ID)"] + [p.name for p in sample_files]
        picked = st.selectbox("Load sample case", sample_opts)
        default_case = "UI-MANUAL"
        default_inv = "INV-21834"
        if picked != "(Manual invoice ID)":
            data = json.loads((sample_dir / picked).read_text(encoding="utf-8"))
            default_case = data.get("case_id", default_case)
            default_inv = data.get("input", {}).get("invoice_id", default_inv)

        col1, col2, col3 = st.columns([2, 2, 1])
        case_id = col1.text_input("Case ID", value=default_case)
        invoice_id = col2.text_input("Invoice ID", value=default_inv)
        auto_approve = col3.checkbox("Auto-approve", value=False)

        if st.button("Run Invoice Audit", type="primary"):
            with st.spinner(f"Running multi-agent graph for {invoice_id}..."):
                try:
                    res = run_case(
                        {"case_id": case_id.strip(), "input": {"invoice_id": invoice_id.strip()}},
                        auto_approve=auto_approve,
                    )
                    st.success(
                        f"Completed: {res['decision'].upper()} / {res['reason_code']} "
                        f"(status: {res.get('approval_status')}, run_id: {res.get('run_id')})"
                    )
                    st.json(res)
                except Exception as exc:
                    st.error(f"Run failed: {type(exc).__name__}: {exc}")

    with tab_all:
        st.subheader("All Recorded Runs")
        runs = list_runs(limit=100)
        if not runs:
            st.info("No runs recorded yet.")
        else:
            summary_rows = [
                {
                    "run_id": r["run_id"],
                    "case_id": r["case_id"],
                    "invoice_id": r["invoice_id"],
                    "decision": r["result"].get("decision"),
                    "reason_code": r["result"].get("reason_code"),
                    "amount": r["result"].get("amount"),
                    "status": r["status"],
                    "conflict_rounds": r["result"].get("conflict_rounds", 0),
                    "security_alerts": len(r.get("security_flags") or []),
                    "updated_at": r["updated_at"],
                }
                for r in runs
            ]
            st.dataframe(summary_rows, use_container_width=True, hide_index=True)

    with tab_erp:
        st.subheader("Mock ERP Payment Status (`mock_system/erp_payment_status.jsonl`)")
        erp_rows = _load_erp_records()
        if erp_rows:
            st.dataframe(erp_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No finalized ERP records written yet.")

        st.subheader("Vendor Outbox (`mock_system/outbox/*.md`)")
        emails = _load_outbox_emails()
        if not emails:
            st.info("No vendor hold emails written yet (only 'hold' decisions email vendors).")
        else:
            for p in emails:
                with st.expander(p.name):
                    st.markdown(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
