"""LangGraph orchestrator state machine for UC1: Invoice Exception Desk.

Graph topology:
    orchestrator_plan
        -> run_specialists (parallel ThreadPoolExecutor: vendor_fraud, three_way_match, optional agreements_comms)
        -> detect_conflicts
            --[conflict & conflict_round < 2]--> resolve_conflict --> detect_conflicts
            --[otherwise]----------------------> arbiter_judge (with bounded corrective retry / safeguard)
        -> conditional:
            --[decision == 'hold']-------------> vendor_comms_agent --> finalize_or_pause
            --[decision in ('pay','escalate')]-> finalize_or_pause (skips vendor_comms_agent)
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents import (
    make_missing_invoice_findings,
    run_agreements_comms_agent,
    run_arbiter_judge,
    run_orchestrator_plan,
    run_three_way_match_agent,
    run_vendor_comms_agent,
    run_vendor_fraud_agent,
)
from app.llm import LLMClient
from app.mock_system import commit_decision
from app.models import (
    AgreementsCommsReport,
    DecisionEnum,
    HoldEmailDraft,
    InvoiceResult,
    OrchestratorPlan,
    ReasonCodeEnum,
    ThreeWayMatchReport,
    VendorFraudReport,
)
from app.persistence import save_run
from app.tools import get_invoice_header
from app.tracing import TraceLogger
from app.validation import (
    compute_expected_policy_verdict,
    sanitize_vendor_report,
    validate_arbiter_decision,
)

MAX_CONFLICT_ROUNDS = 2


class APGraphState(TypedDict, total=False):
    case_id: str
    invoice_id: str
    run_id: str
    trace_id: str
    auto_approve: bool

    invoice_header: dict[str, Any]
    invoice_found: bool
    plan: OrchestratorPlan
    executed_specialists: list[str]
    skipped_specialists: dict[str, str]

    vendor_report: VendorFraudReport
    match_report: ThreeWayMatchReport
    agreements_report: AgreementsCommsReport | None
    security_flags: list[dict[str, Any]]

    conflict_round: int
    pending_conflict: dict[str, Any] | None
    approved_price_overrides: dict[str, dict[str, Any]]
    overrides_applied: bool

    result: dict[str, Any]
    hold_email_draft: HoldEmailDraft | None
    approval_status: str


def build_ap_graph(llm: LLMClient, trace: TraceLogger):
    """Compile and return the LangGraph StateGraph bound to llm and trace."""

    def node_orchestrator_plan(state: APGraphState) -> dict[str, Any]:
        invoice_id = state["invoice_id"]
        header = get_invoice_header(invoice_id)
        trace.log_tool_call(
            agent="orchestrator",
            tool="get_invoice_header",
            args={"invoice_id": invoice_id},
            ok=bool(header.get("found")),
            latency_ms=0.0,
            error=header.get("error"),
            result_preview=str(header)[:250],
        )

        if not header.get("found"):
            vr, mr = make_missing_invoice_findings(invoice_id)
            skipped = {
                "vendor_fraud_agent": f"Invoice {invoice_id} missing from database.",
                "three_way_match_agent": f"Invoice {invoice_id} missing from database.",
                "agreements_comms_agent": f"Invoice {invoice_id} missing from database.",
                "vendor_comms_agent": "Escalation for missing invoice record; no vendor email sent.",
            }
            plan = OrchestratorPlan(
                selected_specialists=[],
                skipped_specialists=skipped,
                rationale=f"Invoice {invoice_id} not found in ap.sqlite; escalating safely without hallucinating figures.",
            )
            trace.log_routing(
                selected_specialists=[],
                skipped_specialists=skipped,
                rationale=plan.rationale,
            )
            return {
                "invoice_header": {"invoice_id": invoice_id, "total": None, "found": False},
                "invoice_found": False,
                "plan": plan,
                "executed_specialists": [],
                "skipped_specialists": skipped,
                "vendor_report": vr,
                "match_report": mr,
                "agreements_report": None,
                "security_flags": [],
                "conflict_round": 0,
                "pending_conflict": None,
                "approved_price_overrides": {},
                "overrides_applied": False,
            }

        plan = run_orchestrator_plan(llm=llm, trace=trace, invoice_header=header)
        trace.log_routing(
            selected_specialists=plan.selected_specialists,
            skipped_specialists=plan.skipped_specialists,
            rationale=plan.rationale,
        )
        return {
            "invoice_header": header,
            "invoice_found": True,
            "plan": plan,
            "executed_specialists": [],
            "skipped_specialists": dict(plan.skipped_specialists),
            "security_flags": [],
            "conflict_round": 0,
            "pending_conflict": None,
            "approved_price_overrides": {},
            "overrides_applied": False,
        }

    def node_run_specialists(state: APGraphState) -> dict[str, Any]:
        if not state.get("invoice_found", True):
            return {}

        header = state["invoice_header"]
        selected = state["plan"].selected_specialists
        executed: list[str] = []
        results: dict[str, Any] = {}

        # Execute independent first-wave specialists concurrently.
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures: dict[str, Any] = {}
            if "vendor_fraud_agent" in selected:
                futures["vendor_fraud_agent"] = pool.submit(
                    run_vendor_fraud_agent, llm=llm, trace=trace, invoice_header=header
                )
            if "three_way_match_agent" in selected:
                futures["three_way_match_agent"] = pool.submit(
                    run_three_way_match_agent, llm=llm, trace=trace, invoice_header=header
                )
            if "agreements_comms_agent" in selected:
                futures["agreements_comms_agent"] = pool.submit(
                    run_agreements_comms_agent, llm=llm, trace=trace, invoice_header=header
                )
            for name, fut in futures.items():
                results[name] = fut.result()
                executed.append(name)

        vendor_report = results["vendor_fraud_agent"]
        vendor_report, dropped_codes = sanitize_vendor_report(vendor_report, header)
        if dropped_codes:
            trace.log(
                "specialist_grounding_correction",
                agent="vendor_fraud_agent",
                dropped_reason_codes=dropped_codes,
            )

        agreements_report: AgreementsCommsReport | None = results.get("agreements_comms_agent")
        security_flags: list[dict[str, Any]] = []
        if agreements_report and agreements_report.security_flags:
            security_flags = list(agreements_report.security_flags)
            trace.log_security_alert(agent="agreements_comms_agent", flags=security_flags)

        return {
            "vendor_report": vendor_report,
            "match_report": results["three_way_match_agent"],
            "agreements_report": agreements_report,
            "executed_specialists": executed,
            "security_flags": security_flags,
        }

    def node_detect_conflicts(state: APGraphState) -> dict[str, Any]:
        if not state.get("invoice_found", True):
            return {"pending_conflict": None}

        conflict_round = state.get("conflict_round", 0)
        if conflict_round >= MAX_CONFLICT_ROUNDS:
            trace.log(
                "conflict_cap_reached",
                round_no=conflict_round,
                message="Reached max 2 conflict send-back rounds; proceeding to arbiter.",
            )
            return {"pending_conflict": None}

        match_report = state["match_report"]
        agreements_report = state.get("agreements_report")
        has_price_variance = any(
            f.reason_code == ReasonCodeEnum.PRICE_VARIANCE for f in match_report.findings
        )
        applicable_prices = (
            agreements_report.applicable_revised_prices if agreements_report else {}
        )

        # Real business conflict: 3-way match flagged PRICE_VARIANCE against PO price,
        # while Agreements & Comms found an applicable signed price revision agreement!
        if has_price_variance and applicable_prices:
            overrides_to_apply = {
                item_code: {
                    "price": info["price"],
                    "agreement_id": info["agreement_id"],
                }
                for item_code, info in applicable_prices.items()
            }
            # Trigger send-back if overrides haven't been applied yet, OR if a mocked
            # specialist keeps disagreeing (demonstrating the hard cap at 2 rounds).
            flagged_items = {
                ln.item_code
                for ln in match_report.lines
                if "PRICE_VARIANCE" in ln.issues
            }
            overlapping_items = flagged_items & set(overrides_to_apply.keys())
            if overlapping_items or not state.get("overrides_applied", False):
                next_round = conflict_round + 1
                conflict_info = {
                    "round_no": next_round,
                    "reason": (
                        f"three_way_match_agent flagged PRICE_VARIANCE on item(s) "
                        f"{sorted(overlapping_items or set(overrides_to_apply.keys()))}, "
                        f"but agreements_comms_agent verified applicable signed agreement price revision(s)."
                    ),
                    "target_agent": "three_way_match_agent",
                    "approved_price_overrides": overrides_to_apply,
                }
                trace.log_conflict(
                    round_no=next_round,
                    reason=conflict_info["reason"],
                    target_agent="three_way_match_agent",
                    details={"overrides": overrides_to_apply},
                )
                return {
                    "pending_conflict": conflict_info,
                    "approved_price_overrides": overrides_to_apply,
                }

        return {"pending_conflict": None}

    def route_after_conflict_check(state: APGraphState) -> Literal["resolve_conflict", "arbiter_judge"]:
        if state.get("pending_conflict") is not None and state.get("conflict_round", 0) < MAX_CONFLICT_ROUNDS:
            return "resolve_conflict"
        return "arbiter_judge"

    def node_resolve_conflict(state: APGraphState) -> dict[str, Any]:
        conflict = state["pending_conflict"] or {}
        next_round = state.get("conflict_round", 0) + 1
        overrides = state.get("approved_price_overrides") or {}
        updated_match = run_three_way_match_agent(
            llm=llm,
            trace=trace,
            invoice_header=state["invoice_header"],
            approved_price_overrides=overrides,
            critique=conflict.get("reason", "Re-audit using verified signed agreement prices."),
        )
        return {
            "match_report": updated_match,
            "conflict_round": next_round,
            "pending_conflict": None,
            "overrides_applied": True,
        }

    def node_arbiter_judge(state: APGraphState) -> dict[str, Any]:
        header = state["invoice_header"]
        vendor_report = state["vendor_report"]
        match_report = state["match_report"]
        agreements_report = state.get("agreements_report")

        expected = compute_expected_policy_verdict(
            invoice_header=header,
            vendor_report=vendor_report,
            match_report=match_report,
            agreements_report=agreements_report,
        )

        # Preserve applicable agreement IDs in citations when overrides were used.
        if state.get("overrides_applied") and agreements_report:
            for info in agreements_report.applicable_revised_prices.values():
                agr_id = str(info.get("agreement_id", ""))
                if agr_id and agr_id not in expected.required_citations:
                    expected.required_citations.append(agr_id)

        feedback: str | None = None
        chosen_result: dict[str, Any] | None = None
        max_arbiter_rounds = 2

        for attempt in range(1, max_arbiter_rounds + 1):
            draft = run_arbiter_judge(
                llm=llm,
                trace=trace,
                invoice_header=header,
                vendor_report=vendor_report,
                match_report=match_report,
                agreements_report=agreements_report,
                validation_feedback=feedback,
            )
            merged_cites = list(dict.fromkeys([*draft.citations, *expected.required_citations]))
            candidate = {
                "case_id": state["case_id"],
                "decision": draft.decision.value,
                "reason_code": draft.reason_code.value,
                "other_reasons": [r.value for r in draft.other_reasons],
                "amount": draft.amount,
                "citations": list(dict.fromkeys(draft.citations)),
                "needs_human": draft.needs_human,
                "trace_id": state["trace_id"],
                "lines": [ln.model_dump() for ln in match_report.lines],
                "summary": draft.summary,
            }
            errors = validate_arbiter_decision(candidate, expected)
            if not errors:
                candidate["citations"] = merged_cites
                chosen_result = candidate
                break
            trace.log(
                "arbiter_validation_retry",
                attempt=attempt,
                errors=errors,
            )
            feedback = "\n".join(f"- {e}" for e in errors)

        if chosen_result is None:
            # Deterministic policy safeguard: never allow an invalid/injected arbiter reply
            # to bypass AP-POL 7.1 precedence or AP-POL 8.1/8.2 approval thresholds.
            trace.log(
                "policy_safeguard_applied",
                reason="Arbiter output disagreed with deterministic AP-POL verification after retries.",
                expected_decision=expected.decision,
                expected_reason_code=expected.reason_code,
                expected_needs_human=expected.needs_human,
            )
            chosen_result = {
                "case_id": state["case_id"],
                "decision": expected.decision,
                "reason_code": expected.reason_code,
                "other_reasons": expected.other_reasons,
                "amount": expected.amount,
                "citations": expected.required_citations,
                "needs_human": expected.needs_human,
                "trace_id": state["trace_id"],
                "lines": [ln.model_dump() for ln in match_report.lines],
                "summary": (
                    f"Decision '{expected.decision}' ({expected.reason_code}) verified against "
                    "AP-POL rules and tool evidence."
                ),
            }

        # Attach full audit metadata.
        chosen_result["run_id"] = state["run_id"]
        chosen_result["invoice_id"] = state["invoice_id"]
        chosen_result["conflict_rounds"] = state.get("conflict_round", 0)
        chosen_result["security_flags"] = state.get("security_flags", [])

        return {"result": chosen_result}

    def route_after_arbiter(state: APGraphState) -> Literal["vendor_comms_agent", "finalize_or_pause"]:
        decision = state["result"]["decision"]
        if decision == DecisionEnum.HOLD.value and state.get("invoice_found", True):
            return "vendor_comms_agent"
        return "finalize_or_pause"

    def node_vendor_comms_agent(state: APGraphState) -> dict[str, Any]:
        result = state["result"]
        draft = run_vendor_comms_agent(
            llm=llm,
            trace=trace,
            invoice_header=state["invoice_header"],
            vendor_report=state["vendor_report"],
            match_report=state["match_report"],
            decision=result["decision"],
            reason_code=result["reason_code"],
            other_reasons=result.get("other_reasons", []),
        )
        executed = list(state.get("executed_specialists", []))
        if "vendor_comms_agent" not in executed:
            executed.append("vendor_comms_agent")
        skipped = dict(state.get("skipped_specialists", {}))
        skipped.pop("vendor_comms_agent", None)
        return {
            "hold_email_draft": draft,
            "executed_specialists": executed,
            "skipped_specialists": skipped,
        }

    def node_finalize_or_pause(state: APGraphState) -> dict[str, Any]:
        result = dict(state["result"])
        executed = list(state.get("executed_specialists", []))
        skipped = dict(state.get("skipped_specialists", {}))
        if result["decision"] != DecisionEnum.HOLD.value:
            skipped.setdefault(
                "vendor_comms_agent",
                f"Skipped because decision is '{result['decision']}' (AP-POL 9.1 emails vendors only on 'hold').",
            )

        plan_summary = {
            "selected_specialists": executed,
            "skipped_specialists": skipped,
            "rationale": state["plan"].rationale,
        }
        result["orchestrator_plan"] = plan_summary

        hold_email: HoldEmailDraft | None = state.get("hold_email_draft")
        hold_email_dict = hold_email.model_dump() if hold_email else None

        needs_human = bool(result["needs_human"])
        auto_approve = bool(state.get("auto_approve", False))

        if (not needs_human) or auto_approve:
            approval_status = "auto_approved" if needs_human else "not_required"
            result["approval_status"] = approval_status
            validated = InvoiceResult.model_validate(result).model_dump(mode="json")
            commit_decision(validated, hold_email_dict)
            trace.log(
                "run_finalized",
                approval_status=approval_status,
                mock_system_written=True,
                decision=validated["decision"],
                reason_code=validated["reason_code"],
            )
        else:
            approval_status = "pending"
            result["approval_status"] = approval_status
            validated = InvoiceResult.model_validate(result).model_dump(mode="json")
            trace.log(
                "run_paused",
                approval_status="pending",
                mock_system_written=False,
                decision=validated["decision"],
                reason_code=validated["reason_code"],
            )

        save_run(
            run_id=state["run_id"],
            case_id=state["case_id"],
            invoice_id=state["invoice_id"],
            trace_id=state["trace_id"],
            status=approval_status,
            result=validated,
            orchestrator_plan=plan_summary,
            hold_email=hold_email_dict,
            security_flags=state.get("security_flags", []),
        )
        return {"result": validated, "approval_status": approval_status}

    graph = StateGraph(APGraphState)
    graph.add_node("orchestrator_plan", node_orchestrator_plan)
    graph.add_node("run_specialists", node_run_specialists)
    graph.add_node("detect_conflicts", node_detect_conflicts)
    graph.add_node("resolve_conflict", node_resolve_conflict)
    graph.add_node("arbiter_judge", node_arbiter_judge)
    graph.add_node("vendor_comms_agent", node_vendor_comms_agent)
    graph.add_node("finalize_or_pause", node_finalize_or_pause)

    graph.add_edge(START, "orchestrator_plan")
    graph.add_edge("orchestrator_plan", "run_specialists")
    graph.add_edge("run_specialists", "detect_conflicts")
    graph.add_conditional_edges(
        "detect_conflicts",
        route_after_conflict_check,
        {
            "resolve_conflict": "resolve_conflict",
            "arbiter_judge": "arbiter_judge",
        },
    )
    graph.add_edge("resolve_conflict", "detect_conflicts")
    graph.add_conditional_edges(
        "arbiter_judge",
        route_after_arbiter,
        {
            "vendor_comms_agent": "vendor_comms_agent",
            "finalize_or_pause": "finalize_or_pause",
        },
    )
    graph.add_edge("vendor_comms_agent", "finalize_or_pause")
    graph.add_edge("finalize_or_pause", END)

    return graph.compile()


def execute_case(
    case: dict[str, Any],
    *,
    auto_approve: bool = False,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Run one case dict end-to-end through the LangGraph multi-agent system."""
    case_id = str(case["case_id"])
    invoice_id = str(case["input"]["invoice_id"])
    run_id = f"RUN-{uuid.uuid4().hex[:10].upper()}"
    trace_id = f"TRC-{case_id}-{uuid.uuid4().hex[:8]}"

    trace = TraceLogger(trace_id=trace_id, run_id=run_id, case_id=case_id, invoice_id=invoice_id)
    llm = llm_client or LLMClient()
    app = build_ap_graph(llm, trace)

    final_state = app.invoke(
        {
            "case_id": case_id,
            "invoice_id": invoice_id,
            "run_id": run_id,
            "trace_id": trace_id,
            "auto_approve": auto_approve,
        }
    )
    return final_state["result"]
