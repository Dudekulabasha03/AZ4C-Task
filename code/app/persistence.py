"""Restart-safe SQLite persistence for paused/completed runs and HITL approvals."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from app.config import get_state_db_path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    db_path = get_state_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            invoice_id TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            status TEXT NOT NULL,
            result_json TEXT NOT NULL,
            orchestrator_plan_json TEXT NOT NULL,
            hold_email_json TEXT,
            security_flags_json TEXT NOT NULL,
            out_path TEXT,
            approval_action TEXT,
            approval_note TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def save_run(
    *,
    run_id: str,
    case_id: str,
    invoice_id: str,
    trace_id: str,
    status: str,
    result: dict[str, Any],
    orchestrator_plan: dict[str, Any],
    hold_email: dict[str, Any] | None = None,
    security_flags: list[dict[str, Any]] | None = None,
    out_path: str | None = None,
) -> None:
    """Persist or update a run checkpoint atomically."""
    now = _utc_now()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO runs (
                run_id, case_id, invoice_id, trace_id, status,
                result_json, orchestrator_plan_json, hold_email_json,
                security_flags_json, out_path, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status = excluded.status,
                result_json = excluded.result_json,
                orchestrator_plan_json = excluded.orchestrator_plan_json,
                hold_email_json = excluded.hold_email_json,
                security_flags_json = excluded.security_flags_json,
                out_path = COALESCE(excluded.out_path, runs.out_path),
                updated_at = excluded.updated_at
            """,
            (
                run_id,
                case_id,
                invoice_id,
                trace_id,
                status,
                json.dumps(result, ensure_ascii=False),
                json.dumps(orchestrator_plan, ensure_ascii=False),
                json.dumps(hold_email, ensure_ascii=False) if hold_email else None,
                json.dumps(security_flags or [], ensure_ascii=False),
                out_path,
                now,
                now,
            ),
        )
        conn.commit()


def set_run_out_path(run_id: str, out_path: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE runs SET out_path = ?, updated_at = ? WHERE run_id = ?",
            (out_path, _utc_now(), run_id),
        )
        conn.commit()


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "case_id": row["case_id"],
        "invoice_id": row["invoice_id"],
        "trace_id": row["trace_id"],
        "status": row["status"],
        "result": json.loads(row["result_json"]),
        "orchestrator_plan": json.loads(row["orchestrator_plan_json"]),
        "hold_email": json.loads(row["hold_email_json"]) if row["hold_email_json"] else None,
        "security_flags": json.loads(row["security_flags_json"]),
        "out_path": row["out_path"],
        "approval_action": row["approval_action"],
        "approval_note": row["approval_note"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_run(run_id: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    return _deserialize_row(row)


def list_runs(status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    with _connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM runs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_deserialize_row(r) for r in rows]


def update_run_approval(
    *,
    run_id: str,
    status: str,
    action: str,
    result: dict[str, Any],
    note: str = "",
) -> dict[str, Any] | None:
    now = _utc_now()
    with _connect() as conn:
        conn.execute(
            """
            UPDATE runs
            SET status = ?, approval_action = ?, approval_note = ?,
                result_json = ?, updated_at = ?
            WHERE run_id = ?
            """,
            (
                status,
                action,
                note,
                json.dumps(result, ensure_ascii=False),
                now,
                run_id,
            ),
        )
        conn.commit()
    return get_run(run_id)
