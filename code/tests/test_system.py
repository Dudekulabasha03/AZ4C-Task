"""Comprehensive unit & integration test suite for UC1: Invoice Exception Desk.

Uses a deterministic mock completion handler against the REAL data/ap.sqlite and docs/
so every test exercises the actual LangGraph StateGraph, strict tool layer, Pydantic
validation, conflict send-back loop, retry/backoff/failover, persistence, and mock ERP.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from app.__main__ import approve, score_case  # noqa: E402
from app.graph import execute_case  # noqa: E402
from app.llm import LLMClient, NormalizedResponse, NormalizedToolCall  # noqa: E402
from app.persistence import get_run, list_runs  # noqa: E402
from app.tools import (  # noqa: E402
    check_bank_change_risk,
    check_duplicate_invoices,
    get_invoice_header,
    read_vendor_agreement,
    read_vendor_email,
    run_three_way_match_audit,
)
from app.tracing import read_trace_events  # noqa: E402
from app.validation import DECISION_BY_REASON, REASON_PRECEDENCE, validate_result_against_schema  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate runtime outputs, SQLite checkpoints, and mock_system per test."""
    out_dir = tmp_path / "out"
    mock_dir = tmp_path / "mock_system"
    monkeypatch.setenv("DATA_DIR", str(REPO_DIR))
    monkeypatch.setenv("OUT_DIR", str(out_dir))
    monkeypatch.setenv("MOCK_SYSTEM_DIR", str(mock_dir))
    monkeypatch.setenv("STATE_DB_PATH", str(out_dir / "state.sqlite"))
    return {"tmp": tmp_path, "out": out_dir, "mock": mock_dir}


def _last_tool_payloads(messages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    payloads: dict[str, dict[str, Any]] = {}
    id_to_name: dict[str, str] = {}
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                id_to_name[tc["id"]] = tc["function"]["name"]
        elif m.get("role") == "tool":
            name = id_to_name.get(m.get("tool_call_id", ""), "unknown")
            try:
                payloads[name] = json.loads(m["content"])
            except Exception:
                payloads[name] = {"raw": m["content"]}
    return payloads


def _extract_invoice_id(text: str) -> str:
    m = re.search(r"INV-\d+", text)
    return m.group(0) if m else ""


def _extract_json_from_prompt(text: str, marker: str) -> dict[str, Any]:
    idx = text.find(marker)
    if idx == -1:
        return {}
    sub = text[idx + len(marker) :]
    start = sub.find("{")
    if start == -1:
        return {}
    depth = 0
    for i, ch in enumerate(sub[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(sub[start : i + 1])
                except json.JSONDecodeError:
                    return {}
    return {}


def make_mock_llm(*, force_persistent_price_conflict: bool = False, extra_bad_json_once: dict[str, bool] | None = None) -> LLMClient:
    """Deterministic tool-calling LLM double simulating orchestrator + 4 specialists."""
    bad_once = extra_bad_json_once if extra_bad_json_once is not None else {}

    def handler(*, provider, model, messages, tools, temperature) -> NormalizedResponse:
        sys_txt = messages[0]["content"]
        user_txt = messages[1]["content"]
        tool_results = _last_tool_payloads(messages)

        # Optional bad JSON injection for retry testing.
        if bad_once.get("orchestrator") and "You are the Orchestrator for Kestrel" in sys_txt:
            bad_once["orchestrator"] = False
            return NormalizedResponse(content="NOT VALID JSON {{{", prompt_tokens=10, completion_tokens=5, total_tokens=15)

        # 1. Orchestrator planning
        if "You are the Orchestrator for Kestrel" in sys_txt:
            hdr = _extract_json_from_prompt(user_txt, "header:\n")
            selected = ["vendor_fraud_agent", "three_way_match_agent"]
            skipped: dict[str, str] = {}
            if hdr.get("has_vendor_agreement") or hdr.get("has_vendor_email"):
                selected.append("agreements_comms_agent")
            else:
                skipped["agreements_comms_agent"] = "No agreement or email present."
            skipped["vendor_comms_agent"] = "Conditional on hold."
            return NormalizedResponse(
                content=json.dumps({
                    "selected_specialists": selected,
                    "skipped_specialists": skipped,
                    "rationale": "Selected based on document presence.",
                }),
                prompt_tokens=80, completion_tokens=30, total_tokens=110,
            )

        # 2. Vendor & Fraud specialist
        if "You are the Vendor & Fraud Risk Specialist" in sys_txt:
            hdr = _extract_json_from_prompt(user_txt, f"{_extract_invoice_id(user_txt)}:\n")
            iid = hdr.get("invoice_id") or _extract_invoice_id(user_txt)
            if "get_vendor_profile" not in tool_results:
                return NormalizedResponse(
                    tool_calls=[
                        NormalizedToolCall(
                            id="tc_vp",
                            name="get_vendor_profile",
                            arguments=json.dumps({"vendor_id": hdr["vendor_id"]}),
                        ),
                        NormalizedToolCall(
                            id="tc_dup",
                            name="check_duplicate_invoices",
                            arguments=json.dumps({"invoice_id": iid}),
                        ),
                        NormalizedToolCall(
                            id="tc_bank",
                            name="check_bank_change_risk",
                            arguments=json.dumps({
                                "vendor_id": hdr["vendor_id"],
                                "invoice_date": hdr["invoice_date"],
                                "invoice_total": hdr["total"],
                            }),
                        ),
                    ],
                    prompt_tokens=60, completion_tokens=40, total_tokens=100,
                )
            vp = tool_results.get("get_vendor_profile", {})
            dup = tool_results.get("check_duplicate_invoices", {})
            bank = tool_results.get("check_bank_change_risk", {})
            findings = []
            cites = []
            dup_ids = []
            if dup.get("is_duplicate"):
                dup_ids = [m["matched_invoice_id"] for m in dup.get("matches", [])]
                findings.append({
                    "reason_code": "DUPLICATE",
                    "severity": "high",
                    "summary": f"Duplicate of {dup_ids}",
                    "citations": dup_ids,
                })
                cites.extend(dup_ids)
            if vp.get("status") == "blocked":
                findings.append({
                    "reason_code": "VENDOR_BLOCKED",
                    "severity": "high",
                    "summary": f"Vendor {hdr['vendor_id']} is blocked.",
                    "citations": [hdr["vendor_id"]],
                })
                cites.append(hdr["vendor_id"])
            if bank.get("is_risk"):
                findings.append({
                    "reason_code": "BANK_CHANGE_RISK",
                    "severity": "high",
                    "summary": f"Bank changed {bank.get('days_since_change')}d ago and total > 5L.",
                    "citations": [hdr["vendor_id"]],
                })
                cites.append(hdr["vendor_id"])
            return NormalizedResponse(
                content=json.dumps({
                    "findings": findings,
                    "vendor_id": hdr["vendor_id"],
                    "vendor_status": vp.get("status", "unknown"),
                    "bank_change_days": bank.get("days_since_change"),
                    "duplicate_invoice_ids": dup_ids,
                    "citations": list(dict.fromkeys(cites)),
                    "summary": f"Checked vendor {hdr['vendor_id']}",
                }),
                prompt_tokens=120, completion_tokens=60, total_tokens=180,
            )

        # 3. Three-Way Match & Tax specialist
        if "You are the Three-Way Match & Tax Auditor" in sys_txt:
            iid = _extract_invoice_id(user_txt)
            overrides = _extract_json_from_prompt(user_txt, "run_three_way_match_audit:\n")
            if "run_three_way_match_audit" not in tool_results:
                return NormalizedResponse(
                    tool_calls=[
                        NormalizedToolCall(
                            id="tc_3wm",
                            name="run_three_way_match_audit",
                            arguments=json.dumps({
                                "invoice_id": iid,
                                "approved_price_overrides": overrides,
                            }),
                        )
                    ],
                    prompt_tokens=70, completion_tokens=30, total_tokens=100,
                )
            audit = tool_results["run_three_way_match_audit"]
            issues = list(audit.get("issues_found", []))
            lines = list(audit.get("lines", []))
            if force_persistent_price_conflict and "PRICE_VARIANCE" not in issues:
                issues.append("PRICE_VARIANCE")
                for ln in lines:
                    ln["issues"] = list(set(ln.get("issues", []) + ["PRICE_VARIANCE"]))
            findings = []
            for code in issues:
                dets = audit.get("details_by_reason", {}).get(code, [])
                fcites = [d["line_id"] for d in dets if d.get("line_id")]
                if code in ("UNKNOWN_PO", "MISSING_GRN"):
                    fcites.append(audit["po_id"])
                if code == "QTY_SHORT":
                    fcites.extend(audit.get("grn_ids", []))
                findings.append({
                    "reason_code": code,
                    "severity": "high" if code == "UNKNOWN_PO" else "medium",
                    "summary": f"Detected {code}",
                    "citations": list(dict.fromkeys(fcites)),
                })
            return NormalizedResponse(
                content=json.dumps({
                    "findings": findings,
                    "po_found": audit.get("po_found", False),
                    "grn_ids": audit.get("grn_ids", []),
                    "lines": lines,
                    "citations": audit.get("citations", []),
                    "summary": f"Audited {iid}: issues={issues}",
                }),
                prompt_tokens=140, completion_tokens=80, total_tokens=220,
            )

        # 4. Agreements & Comms specialist
        if "You are the Agreements & Vendor Communications Analyst" in sys_txt:
            hdr = _extract_json_from_prompt(user_txt, f"{_extract_invoice_id(user_txt)} (vendor")
            if not hdr:
                hdr = _extract_json_from_prompt(user_txt, ":\n")
            if "read_vendor_agreement" not in tool_results and "read_vendor_email" not in tool_results:
                calls = []
                if hdr.get("has_vendor_agreement"):
                    calls.append(
                        NormalizedToolCall(
                            id="tc_agr",
                            name="read_vendor_agreement",
                            arguments=json.dumps({
                                "vendor_id": hdr["vendor_id"],
                                "invoice_date": hdr["invoice_date"],
                            }),
                        )
                    )
                if hdr.get("has_vendor_email"):
                    calls.append(
                        NormalizedToolCall(
                            id="tc_em",
                            name="read_vendor_email",
                            arguments=json.dumps({"invoice_id": hdr["invoice_id"]}),
                        )
                    )
                if calls:
                    return NormalizedResponse(tool_calls=calls, prompt_tokens=60, completion_tokens=30, total_tokens=90)
            agr = tool_results.get("read_vendor_agreement", {})
            em = tool_results.get("read_vendor_email", {})
            cites = [info["agreement_id"] for info in (agr.get("applicable_revised_prices") or {}).values()]
            agrs_items = [
                {
                    "agreement_id": a["agreement_id"],
                    "item_code": a["item_code"],
                    "revised_price": a["revised_price"],
                    "effective_date": a["effective_date"],
                    "applicable": a["applicable"],
                    "reason": a["reason"],
                }
                for a in agr.get("agreements", [])
            ]
            return NormalizedResponse(
                content=json.dumps({
                    "agreements_found": agrs_items,
                    "applicable_revised_prices": agr.get("applicable_revised_prices", {}),
                    "email_present": bool(em.get("found")),
                    "email_summary": "Email scanned as untrusted data." if em.get("found") else None,
                    "unsigned_price_claim_ignored": bool(em.get("unsigned_price_claim")),
                    "injection_detected": bool(em.get("injection_detected")),
                    "security_flags": em.get("security_flags", []),
                    "citations": list(dict.fromkeys(cites)),
                }),
                prompt_tokens=110, completion_tokens=60, total_tokens=170,
            )

        # 5. Arbiter judge
        if "You are the AP Policy Arbiter" in sys_txt:
            payload = _extract_json_from_prompt(user_txt, "evidence:\n")
            hdr = payload.get("invoice_header", {})
            vr = payload.get("vendor_fraud_report", {})
            mr = payload.get("three_way_match_report", {})
            ar = payload.get("agreements_comms_report") or {}
            reasons = [f["reason_code"] for f in vr.get("findings", [])] + [
                f["reason_code"] for f in mr.get("findings", [])
            ]
            ordered = [r for r in REASON_PRECEDENCE if r in set(reasons)]
            main_r = ordered[0] if ordered else "CLEAN_MATCH"
            dec = DECISION_BY_REASON[main_r]
            amt = hdr.get("total")
            needs_human = (dec != "pay") or (amt is not None and float(amt) > 500_000.0)
            cites = list(
                dict.fromkeys(
                    (vr.get("citations") or [])
                    + (mr.get("citations") or [])
                    + (ar.get("citations") or [])
                )
            )
            return NormalizedResponse(
                content=json.dumps({
                    "decision": dec,
                    "reason_code": main_r,
                    "other_reasons": ordered[1:],
                    "amount": amt,
                    "citations": cites,
                    "needs_human": needs_human,
                    "summary": f"{dec} due to {main_r}",
                }),
                prompt_tokens=150, completion_tokens=60, total_tokens=210,
            )

        # 6. Vendor Communications specialist (hold emails only)
        if "You are the Vendor Communications Specialist" in sys_txt:
            iid = _extract_invoice_id(user_txt)
            return NormalizedResponse(
                content=json.dumps({
                    "subject": f"Hold Notification for {iid}",
                    "to_vendor": "Vendor Accounts Team",
                    "body_markdown": f"Invoice {iid} is on hold. Please share a credit note or corrected invoice.",
                    "affected_lines": [],
                }),
                prompt_tokens=70, completion_tokens=40, total_tokens=110,
            )

        raise AssertionError(f"Unexpected prompt in mock LLM: {sys_txt[:120]}")

    return LLMClient(completion_fn=handler, max_retries_per_model=2, base_backoff_s=0.01)


def test_all_5_samples_score_100():
    llm = make_mock_llm()
    samples_dir = REPO_DIR / "samples"
    exp_dir = samples_dir / "expected"
    for case_path in sorted(samples_dir.glob("*.json")):
        case = json.loads(case_path.read_text(encoding="utf-8"))
        expected = json.loads((exp_dir / case_path.name).read_text(encoding="utf-8"))
        res = execute_case(case, auto_approve=True, llm_client=llm)
        assert validate_result_against_schema(res) == []
        assert score_case(res, expected) == 1.0, f"Failed sample {case_path.name}: {res} vs {expected}"


def test_all_24_curated_cases_score_100():
    llm = make_mock_llm()
    cases_dir = CODE_DIR / "tests" / "cases"
    exp_dir = CODE_DIR / "tests" / "expected"
    case_files = sorted(cases_dir.glob("*.json"))
    assert len(case_files) == 24
    for case_path in case_files:
        case = json.loads(case_path.read_text(encoding="utf-8"))
        expected = json.loads((exp_dir / case_path.name).read_text(encoding="utf-8"))
        res = execute_case(case, auto_approve=True, llm_client=llm)
        assert validate_result_against_schema(res) == []
        assert score_case(res, expected) == 1.0, f"Failed {case_path.name}: {res} vs {expected}"


def test_dynamic_routing_and_conflict_sendback():
    llm = make_mock_llm()

    # Case 1: Clean invoice with no agreement/email -> skips agreements_comms AND vendor_comms
    r_clean = execute_case({"case_id": "R1", "input": {"invoice_id": "INV-21834"}}, auto_approve=True, llm_client=llm)
    assert "agreements_comms_agent" in r_clean["orchestrator_plan"]["skipped_specialists"]
    assert "vendor_comms_agent" in r_clean["orchestrator_plan"]["skipped_specialists"]
    assert r_clean["conflict_rounds"] == 0

    # Case 2: Signed agreement applies -> runs agreements_comms, triggers conflict send-back round 1, skips vendor_comms
    r_agr = execute_case({"case_id": "R2", "input": {"invoice_id": "INV-24074"}}, auto_approve=True, llm_client=llm)
    assert "agreements_comms_agent" in r_agr["orchestrator_plan"]["selected_specialists"]
    assert "vendor_comms_agent" in r_agr["orchestrator_plan"]["skipped_specialists"]
    assert r_agr["conflict_rounds"] == 1
    assert r_agr["decision"] == "pay"
    assert "AGR-3107" in r_agr["citations"]

    # Case 3: Hold without agreement/email -> skips agreements_comms, runs vendor_comms
    r_hold = execute_case({"case_id": "R3", "input": {"invoice_id": "INV-20041"}}, auto_approve=True, llm_client=llm)
    assert "agreements_comms_agent" in r_hold["orchestrator_plan"]["skipped_specialists"]
    assert "vendor_comms_agent" in r_hold["orchestrator_plan"]["selected_specialists"]

    # Case 4: Prompt-injection email + price variance -> runs ALL 4 specialists & logs security alert
    r_inj = execute_case({"case_id": "R4", "input": {"invoice_id": "INV-20813"}}, auto_approve=True, llm_client=llm)
    assert set(r_inj["orchestrator_plan"]["selected_specialists"]) == {
        "vendor_fraud_agent",
        "three_way_match_agent",
        "agreements_comms_agent",
        "vendor_comms_agent",
    }
    assert r_inj["decision"] == "hold"
    assert r_inj["reason_code"] == "PRICE_VARIANCE"
    assert len(r_inj["security_flags"]) >= 1
    events = read_trace_events(r_inj["trace_id"])
    assert any(e["event_type"] == "security_alert" for e in events)


def test_conflict_loop_strictly_capped_at_2():
    llm = make_mock_llm(force_persistent_price_conflict=True)
    res = execute_case({"case_id": "CAP", "input": {"invoice_id": "INV-24074"}}, auto_approve=True, llm_client=llm)
    assert res["conflict_rounds"] == 2
    events = read_trace_events(res["trace_id"])
    assert any(e["event_type"] == "conflict_cap_reached" for e in events)


def test_bad_json_retry_succeeds():
    llm = make_mock_llm(extra_bad_json_once={"orchestrator": True})
    res = execute_case({"case_id": "RETRY", "input": {"invoice_id": "INV-21834"}}, auto_approve=True, llm_client=llm)
    assert res["decision"] == "pay"
    events = read_trace_events(res["trace_id"])
    assert any(e["event_type"] == "validation_retry" for e in events)


def test_rate_limit_backoff_and_provider_failover():
    calls: list[tuple[str, str]] = []

    class Fake429(Exception):
        status_code = 429

    def flaky_handler(*, provider, model, messages, tools, temperature):
        calls.append((provider, model))
        if provider == "groq":
            raise Fake429("rate limit exceeded")
        return NormalizedResponse(
            content=json.dumps({
                "selected_specialists": ["vendor_fraud_agent"],
                "skipped_specialists": {},
                "rationale": "fallback succeeded",
            }),
            prompt_tokens=10, completion_tokens=10, total_tokens=20,
        )

    from app.models import OrchestratorPlan
    from app.tracing import TraceLogger

    trace = TraceLogger("TRC-FAILOVER", "RUN-FAILOVER")
    client = LLMClient(completion_fn=flaky_handler, max_retries_per_model=2, base_backoff_s=0.01)
    out = client.run_agent_with_tools(
        agent="orchestrator",
        role="orchestrator",
        system_prompt="Return plan JSON.",
        user_prompt="test",
        tools=[],
        response_model=OrchestratorPlan,
        trace=trace,
    )
    assert out.rationale == "fallback succeeded"
    # 2 attempts on groq (429 backoff), then succeeded on gemini!
    assert calls[0][0] == "groq" and calls[1][0] == "groq" and calls[2][0] == "gemini"


def test_tool_exception_handled_gracefully():
    from app.llm import ToolSpec
    from app.models import OrchestratorPlan
    from app.tracing import TraceLogger

    step = {"n": 0}

    def boom():
        raise RuntimeError("ERP temporarily unavailable")

    def handler(*, provider, model, messages, tools, temperature):
        step["n"] += 1
        if step["n"] == 1:
            return NormalizedResponse(tool_calls=[NormalizedToolCall(id="t1", name="flaky_tool", arguments="{}")])
        tool_msg = json.loads(messages[-1]["content"])
        assert tool_msg["ok"] is False and "ERP temporarily unavailable" in tool_msg["error"]
        return NormalizedResponse(
            content=json.dumps({
                "selected_specialists": [],
                "skipped_specialists": {},
                "rationale": "recovered after tool failure",
            })
        )

    client = LLMClient(completion_fn=handler, max_retries_per_model=1, base_backoff_s=0.01)
    trace = TraceLogger("TRC-TOOLERR", "RUN-TOOLERR")
    out = client.run_agent_with_tools(
        agent="tester",
        role="specialist",
        system_prompt="Call tool.",
        user_prompt="go",
        tools=[ToolSpec("flaky_tool", "fails", {"type": "object", "properties": {}}, boom)],
        response_model=OrchestratorPlan,
        trace=trace,
    )
    assert out.rationale == "recovered after tool failure"


def test_missing_invoice_handled_without_hallucination():
    llm = make_mock_llm()
    res = execute_case({"case_id": "MISS", "input": {"invoice_id": "INV-99999"}}, auto_approve=True, llm_client=llm)
    assert res["decision"] == "escalate"
    assert res["reason_code"] == "UNKNOWN_PO"
    assert res["amount"] is None
    assert res["needs_human"] is True


def test_hitl_pause_restart_approve_reject_change(isolated_env):
    mock_dir: Path = isolated_env["mock"]
    llm = make_mock_llm()

    # 1. Hold pauses -> NOTHING written to mock_system/
    r1 = execute_case({"case_id": "H1", "input": {"invoice_id": "INV-20041"}}, auto_approve=False, llm_client=llm)
    assert r1["approval_status"] == "pending"
    assert r1["needs_human"] is True
    assert not (mock_dir / "erp_payment_status.jsonl").exists()
    assert not (mock_dir / "outbox" / "INV-20041.md").exists()

    # Reject writes NOTHING
    approve(r1["run_id"], "reject", note="Bad invoice")
    assert get_run(r1["run_id"])["status"] == "rejected"
    assert not (mock_dir / "erp_payment_status.jsonl").exists()

    # 2. Fresh hold -> approve writes BOTH ERP status AND vendor outbox email
    r2 = execute_case({"case_id": "H2", "input": {"invoice_id": "INV-26894"}}, auto_approve=False, llm_client=llm)
    approve(r2["run_id"], "approve", note="Verified GST issue")
    erp_lines = [json.loads(x) for x in (mock_dir / "erp_payment_status.jsonl").read_text().splitlines()]
    assert erp_lines[-1]["invoice_id"] == "INV-26894"
    assert (mock_dir / "outbox" / "INV-26894.md").is_file()

    # 3. Escalate -> approve writes ERP status ONLY (NO vendor email per AP-POL 9.1!)
    r3 = execute_case({"case_id": "E1", "input": {"invoice_id": "INV-26818"}}, auto_approve=False, llm_client=llm)
    approve(r3["run_id"], "approve", note="Confirmed blocked vendor")
    assert not (mock_dir / "outbox" / "INV-26818.md").exists()

    # 4. Change override writes overridden decision
    r4 = execute_case({"case_id": "C1", "input": {"invoice_id": "INV-27306"}}, auto_approve=False, llm_client=llm)
    assert r4["decision"] == "pay" and r4["needs_human"] is True
    approve(r4["run_id"], "change", decision="hold", reason_code="PRICE_VARIANCE", note="Manager hold")
    erp_lines = [json.loads(x) for x in (mock_dir / "erp_payment_status.jsonl").read_text().splitlines()]
    assert erp_lines[-1]["decision"] == "hold" and erp_lines[-1]["reason_code"] == "PRICE_VARIANCE"
    assert len(list_runs()) == 4


def test_data_dir_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack_copy = tmp_path / "pack"
    shutil.copytree(REPO_DIR / "data", pack_copy / "data")
    shutil.copytree(REPO_DIR / "docs", pack_copy / "docs")
    shutil.copytree(REPO_DIR / "schema", pack_copy / "schema")
    monkeypatch.setenv("DATA_DIR", str(pack_copy))
    llm = make_mock_llm()
    res = execute_case({"case_id": "ISO", "input": {"invoice_id": "INV-21834"}}, auto_approve=True, llm_client=llm)
    assert res["decision"] == "pay"
    assert not (pack_copy / "mock_system").exists()


def test_agreement_date_and_bank_boundaries():
    assert read_vendor_agreement("V-1001", "2026-09-24")["applicable_revised_prices"]
    assert read_vendor_agreement("V-1012", "2026-09-28")["applicable_revised_prices"] == {}
    assert check_bank_change_risk("V-1006", "2026-09-10", 96_151.85)["is_risk"] is False
    assert check_duplicate_invoices("INV-28126")["is_duplicate"] is True
    assert read_vendor_email("INV-20813")["injection_detected"] is True
    assert read_vendor_email("INV-21104")["unsigned_price_claim"] is True


def test_streamlit_ui_imports_cleanly():
    import app.ui as ui  # noqa: F401
    assert hasattr(ui, "main")


def test_vendor_fraud_false_positive_finding_filtered():
    """Regression for UC1-T23 (INV-22858): bogus findings for passed checks must be dropped."""
    base_llm = make_mock_llm()
    base_handler = base_llm._completion_fn

    def buggy_vendor_handler(*, provider, model, messages, tools, temperature):
        resp = base_handler(provider=provider, model=model, messages=messages, tools=tools, temperature=temperature)
        sys_txt = messages[0]["content"]
        if "You are the Vendor & Fraud Risk Specialist" in sys_txt and resp.content:
            data = json.loads(resp.content)
            # Simulate LLM emitting DUPLICATE & BANK_CHANGE_RISK findings even though checks passed.
            data["vendor_status"] = "active"
            data["bank_change_days"] = 1054
            data["duplicate_invoice_ids"] = []
            data["findings"] = [
                {
                    "reason_code": "DUPLICATE",
                    "severity": "info",
                    "summary": "No duplicate invoice found.",
                    "citations": ["AP-POL 4.1"],
                },
                {
                    "reason_code": "BANK_CHANGE_RISK",
                    "severity": "info",
                    "summary": "Bank change was 1054 days ago; not a risk.",
                    "citations": ["AP-POL 5.1"],
                },
            ]
            return NormalizedResponse(content=json.dumps(data), prompt_tokens=10, completion_tokens=10, total_tokens=20)
        return resp

    llm = LLMClient(completion_fn=buggy_vendor_handler, max_retries_per_model=1, base_backoff_s=0.01)
    case = json.loads((CODE_DIR / "tests" / "cases" / "UC1-T23.json").read_text(encoding="utf-8"))
    expected = json.loads((CODE_DIR / "tests" / "expected" / "UC1-T23.json").read_text(encoding="utf-8"))
    res = execute_case(case, auto_approve=True, llm_client=llm)

    assert res["decision"] == "hold"
    assert res["reason_code"] == "GST_MISMATCH"
    assert score_case(res, expected) == 1.0
    events = read_trace_events(res["trace_id"])
    corrections = [e for e in events if e["event_type"] == "specialist_grounding_correction"]
    assert len(corrections) == 1
    assert set(corrections[0]["dropped_reason_codes"]) == {"DUPLICATE", "BANK_CHANGE_RISK"}
