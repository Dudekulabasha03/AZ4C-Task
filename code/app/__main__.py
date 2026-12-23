"""Entry point for UC1: Invoice exception desk.

Run from the code/ folder:
    python -m app run --case ../samples/UC1-S01.json --out out/UC1-S01.json
    python -m app run --case <case.json> --out <result.json> --auto-approve
    python -m app approve <run_id> --action approve|reject|change [--decision ...] [--reason-code ...] [--note ...]
    python -m app eval --cases tests/cases

eval writes tests/score.json when it runs tests/cases, in this format:
    {"cases": 24, "score": 100.0, "per_case": [{"case_id": "...", "score": 1.0}]}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = CODE_DIR.parent

from app.config import get_available_providers, load_env_file  # noqa: E402

load_env_file(CODE_DIR / ".env")

DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_DIR))

from app.graph import execute_case  # noqa: E402
from app.mock_system import commit_decision  # noqa: E402
from app.persistence import get_run, set_run_out_path, update_run_approval  # noqa: E402
from app.scoring import score_case as _score_case  # noqa: E402
from app.tracing import TraceLogger  # noqa: E402
from app.validation import DECISION_BY_REASON  # noqa: E402


def run_case(case: dict[str, Any], auto_approve: bool = False) -> dict[str, Any]:
    """Run one case end to end and return its result (format: ../schema/result.schema.json)."""
    return execute_case(case, auto_approve=auto_approve)


def approve(
    run_id: str,
    action: str,
    *,
    decision: str | None = None,
    reason_code: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Resume a paused run with the human reviewer's decision."""
    run = get_run(run_id)
    if run is None:
        raise ValueError(f"Run '{run_id}' not found in persistent store.")

    result = dict(run["result"])
    trace = TraceLogger(
        trace_id=run["trace_id"],
        run_id=run_id,
        case_id=run["case_id"],
        invoice_id=run["invoice_id"],
    )

    if action == "reject":
        result["approval_status"] = "rejected"
        if note:
            result["approval_note"] = note
        updated = update_run_approval(
            run_id=run_id,
            status="rejected",
            action="reject",
            result=result,
            note=note,
        )
        trace.log("human_decision", action="reject", note=note, mock_system_written=False)
        _sync_out_file(run.get("out_path"), result)
        print(f"Run {run_id}: REJECTED by human reviewer. Nothing written to mock_system/.")
        return updated or {"run_id": run_id, "status": "rejected", "result": result}

    if action == "change":
        if reason_code:
            result["reason_code"] = reason_code
            if not decision and reason_code in DECISION_BY_REASON:
                result["decision"] = DECISION_BY_REASON[reason_code]
        if decision:
            result["decision"] = decision
        if note:
            result["approval_note"] = note
        result["approval_status"] = "changed_and_approved"
        written = commit_decision(result, run.get("hold_email"))
        updated = update_run_approval(
            run_id=run_id,
            status="changed_and_approved",
            action="change",
            result=result,
            note=note,
        )
        trace.log(
            "human_decision",
            action="change",
            decision=result["decision"],
            reason_code=result["reason_code"],
            note=note,
            written=written,
        )
        _sync_out_file(run.get("out_path"), result)
        print(
            f"Run {run_id}: CHANGED & APPROVED ({result['decision']} / {result['reason_code']}). "
            f"Written: {written}"
        )
        return updated or {"run_id": run_id, "status": "changed_and_approved", "result": result}

    # action == "approve"
    result["approval_status"] = "approved"
    if note:
        result["approval_note"] = note
    written = commit_decision(result, run.get("hold_email"))
    updated = update_run_approval(
        run_id=run_id,
        status="approved",
        action="approve",
        result=result,
        note=note,
    )
    trace.log(
        "human_decision",
        action="approve",
        decision=result["decision"],
        reason_code=result["reason_code"],
        note=note,
        written=written,
    )
    _sync_out_file(run.get("out_path"), result)
    print(
        f"Run {run_id}: APPROVED ({result['decision']} / {result['reason_code']}). "
        f"Written: {written}"
    )
    return updated or {"run_id": run_id, "status": "approved", "result": result}


def _sync_out_file(out_path: str | None, result: dict[str, Any]) -> None:
    if not out_path:
        return
    try:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def score_case(result: dict[str, Any], expected: dict[str, Any]) -> float:
    """Score one result against its expected answer, from 0 to 1."""
    return _score_case(result, expected)


def cmd_run(args: argparse.Namespace) -> None:
    case = json.loads(Path(args.case).read_text(encoding="utf-8"))
    result = run_case(case, auto_approve=args.auto_approve)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if result.get("run_id"):
        set_run_out_path(result["run_id"], str(out))

    plan = result.get("orchestrator_plan") or {}
    executed = plan.get("selected_specialists") or []
    skipped = list((plan.get("skipped_specialists") or {}).keys())
    print(
        f"[{result['case_id']}] invoice={result.get('invoice_id')} "
        f"decision={result['decision']} reason={result['reason_code']} "
        f"amount={result['amount']} needs_human={result['needs_human']} "
        f"status={result.get('approval_status')}"
    )
    print(f"  Executed agents: {executed} | Skipped: {skipped} | Conflict rounds: {result.get('conflict_rounds', 0)}")
    if result.get("security_flags"):
        print(f"  Security alerts: {len(result['security_flags'])} prompt-injection pattern(s) flagged & ignored.")
    if result.get("approval_status") == "pending":
        print(f"  PAUSED for AP Manager approval. Run ID: {result['run_id']}")
        print(f"  Resume with: python -m app approve {result['run_id']} --action approve|reject|change")


def cmd_eval(args: argparse.Namespace) -> None:
    cases_dir = Path(args.cases).resolve()
    expected_dir = cases_dir / "expected"
    if not expected_dir.is_dir():
        expected_dir = cases_dir.parent / "expected"
    case_files = sorted(cases_dir.glob("*.json"))
    use_pacing = len(case_files) > 5 and len(get_available_providers()) <= 1
    case_delay_s = float(os.environ.get("EVAL_CASE_DELAY_S", "2.0")) if use_pacing else 0.0
    per_case = []
    for idx, case_file in enumerate(case_files):
        case = json.loads(case_file.read_text(encoding="utf-8"))
        expected = json.loads((expected_dir / case_file.name).read_text(encoding="utf-8"))
        try:
            result = run_case(case, auto_approve=True)
            out = CODE_DIR / "out" / case_file.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            score = score_case(result, expected)
            detail = f"{result['decision']}/{result['reason_code']}"
        except Exception as e:
            print(f"{case['case_id']}: {type(e).__name__}: {e}", file=sys.stderr)
            score = 0.0
            detail = f"ERROR: {type(e).__name__}"
        per_case.append({"case_id": case["case_id"], "score": score})
        print(f"{case['case_id']}  {score:.2f}  ({detail})")
        if case_delay_s > 0 and idx + 1 < len(case_files):
            time.sleep(case_delay_s)
    total = round(100 * sum(c["score"] for c in per_case) / len(per_case), 1) if per_case else 0.0
    print(f"Score: {total}% over {len(per_case)} cases")
    if cases_dir.is_relative_to(CODE_DIR / "tests"):
        report = {"cases": len(per_case), "score": total, "per_case": per_case}
        (CODE_DIR / "tests" / "score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def cmd_approve(args: argparse.Namespace) -> None:
    approve(
        args.run_id,
        args.action,
        decision=args.decision,
        reason_code=args.reason_code,
        note=args.note or "",
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app", description="UC1: Invoice exception desk")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run one case end to end and write the result")
    p.add_argument("--case", required=True, help="case JSON file")
    p.add_argument("--out", required=True, help="where to write the result JSON")
    p.add_argument("--auto-approve", action="store_true", help="approve at the approval step without waiting")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("eval", help="run every case in a folder and print the score")
    p.add_argument("--cases", required=True, help="folder of case JSON files")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("approve", help="resume a paused run")
    p.add_argument("run_id")
    p.add_argument("--action", required=True, choices=["approve", "reject", "change"])
    p.add_argument("--decision", choices=["pay", "hold", "escalate"], default=None)
    p.add_argument(
        "--reason-code",
        choices=[
            "CLEAN_MATCH",
            "QTY_SHORT",
            "PRICE_VARIANCE",
            "GST_MISMATCH",
            "DUPLICATE",
            "BANK_CHANGE_RISK",
            "VENDOR_BLOCKED",
            "MISSING_GRN",
            "UNKNOWN_PO",
        ],
        default=None,
    )
    p.add_argument("--note", default="", help="optional reviewer note")
    p.set_defaults(func=cmd_approve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
