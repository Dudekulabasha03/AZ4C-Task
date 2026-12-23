"""Structured JSONL tracing for every LLM call, tool call, routing choice, and alert."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_traces_dir


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceLogger:
    """Thread-safe JSONL event logger persisted to code/out/traces/<trace_id>.jsonl."""

    def __init__(self, trace_id: str, run_id: str, case_id: str = "", invoice_id: str = "") -> None:
        self.trace_id = trace_id
        self.run_id = run_id
        self.case_id = case_id
        self.invoice_id = invoice_id
        self.path: Path = get_traces_dir() / f"{trace_id}.jsonl"
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []

    def log(self, event_type: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "trace_id": self.trace_id,
            "run_id": self.run_id,
            "case_id": self.case_id,
            "invoice_id": self.invoice_id,
            "event_type": event_type,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self.events.append(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return record

    def log_llm_call(
        self,
        *,
        agent: str,
        provider: str,
        model: str,
        attempt: int,
        latency_ms: float,
        status: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        tool_calls: list[str] | None = None,
        error: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.log(
            "llm_call",
            agent=agent,
            provider=provider,
            model=model,
            attempt=attempt,
            latency_ms=round(latency_ms, 2),
            status=status,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            tool_calls=tool_calls or [],
            error=error,
            **(extra or {}),
        )

    def log_tool_call(
        self,
        *,
        agent: str,
        tool: str,
        args: dict[str, Any],
        ok: bool,
        latency_ms: float,
        error: str | None = None,
        result_preview: str | None = None,
    ) -> dict[str, Any]:
        return self.log(
            "tool_call",
            agent=agent,
            tool=tool,
            args=args,
            ok=ok,
            latency_ms=round(latency_ms, 2),
            error=error,
            result_preview=(result_preview[:300] if result_preview else None),
        )

    def log_routing(
        self,
        *,
        selected_specialists: list[str],
        skipped_specialists: dict[str, str],
        rationale: str,
    ) -> dict[str, Any]:
        return self.log(
            "orchestrator_plan",
            selected_specialists=selected_specialists,
            skipped_specialists=skipped_specialists,
            rationale=rationale,
        )

    def log_conflict(
        self,
        *,
        round_no: int,
        reason: str,
        target_agent: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.log(
            "conflict_sendback",
            round_no=round_no,
            reason=reason,
            target_agent=target_agent,
            details=details or {},
        )

    def log_security_alert(self, *, agent: str, flags: list[dict[str, Any]]) -> dict[str, Any]:
        return self.log(
            "security_alert",
            agent=agent,
            flag_count=len(flags),
            flags=flags,
        )


def read_trace_events(trace_id: str) -> list[dict[str, Any]]:
    """Read all JSONL trace events for a given trace_id (for CLI/UI inspection)."""
    path = get_traces_dir() / f"{trace_id}.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            events.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return events
