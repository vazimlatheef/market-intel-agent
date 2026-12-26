"""SQLite trace store. Shares a journal file or uses `:memory:` in tests."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from market_intel.observability.models import RunTrace, TraceSpan
from market_intel.observability.redact import redact_payload

TRACE_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    run_id TEXT PRIMARY KEY,
    prompt_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    fallback_used INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    estimated_cost_usd TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    tool_calls_json TEXT NOT NULL,
    safety_decision TEXT NOT NULL,
    aborted INTEGER NOT NULL,
    abort_reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1)
);

CREATE TABLE IF NOT EXISTS trace_spans (
    span_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    name TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    fallback_used INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    estimated_cost_usd TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    tool_calls_json TEXT NOT NULL,
    safety_decision TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1),
    FOREIGN KEY (run_id) REFERENCES traces(run_id)
);
"""


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("Trace timestamps must be timezone-aware.")
    return value.isoformat()


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


class SqliteTraceStore:
    """Persist redacted run traces and per-step spans."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> None:
        self.path = str(path)
        self._extra_secrets = extra_secrets
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(TRACE_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteTraceStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def record_run(self, trace: RunTrace) -> RunTrace:
        existing = self.get_run(trace.run_id)
        if existing is not None:
            return existing
        redacted_spans = tuple(self._redact_span(span) for span in trace.spans)
        stored = trace.model_copy(update={"spans": redacted_spans})
        self._conn.execute(
            """
            INSERT INTO traces (
                run_id, prompt_id, prompt_version, prompt_hash, model, fallback_used,
                input_tokens, output_tokens, estimated_cost_usd, latency_ms,
                tool_calls_json, safety_decision, aborted, abort_reason, created_at, paper
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                stored.run_id,
                stored.prompt_id,
                stored.prompt_version,
                stored.prompt_hash,
                stored.model,
                int(stored.fallback_used),
                stored.input_tokens,
                stored.output_tokens,
                str(stored.estimated_cost_usd),
                stored.latency_ms,
                json.dumps(list(stored.tool_calls)),
                stored.safety_decision,
                int(stored.aborted),
                stored.abort_reason,
                _iso(stored.created_at),
            ),
        )
        for span in stored.spans:
            self._conn.execute(
                """
                INSERT INTO trace_spans (
                    span_id, run_id, name, prompt_id, prompt_version, prompt_hash,
                    model, fallback_used, input_tokens, output_tokens, estimated_cost_usd,
                    latency_ms, tool_calls_json, safety_decision, payload_json, started_at, paper
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    span.span_id,
                    span.run_id,
                    span.name,
                    span.prompt_id,
                    span.prompt_version,
                    span.prompt_hash,
                    span.model,
                    int(span.fallback_used),
                    span.input_tokens,
                    span.output_tokens,
                    str(span.estimated_cost_usd),
                    span.latency_ms,
                    json.dumps(list(span.tool_calls)),
                    span.safety_decision,
                    json.dumps(span.payload, default=str),
                    _iso(span.started_at),
                ),
            )
        self._conn.commit()
        loaded = self.get_run(trace.run_id)
        assert loaded is not None
        return loaded

    def get_run(self, run_id: str) -> RunTrace | None:
        row = self._conn.execute(
            "SELECT * FROM traces WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        spans = self.list_spans(run_id)
        return self._run_from_row(row, spans)

    def list_runs(self) -> tuple[RunTrace, ...]:
        rows = self._conn.execute(
            "SELECT * FROM traces ORDER BY created_at ASC, run_id ASC"
        ).fetchall()
        return tuple(self._run_from_row(row, self.list_spans(row["run_id"])) for row in rows)

    def list_spans(self, run_id: str) -> tuple[TraceSpan, ...]:
        rows = self._conn.execute(
            "SELECT * FROM trace_spans WHERE run_id = ? ORDER BY started_at ASC, span_id ASC",
            (run_id,),
        ).fetchall()
        return tuple(self._span_from_row(row) for row in rows)

    def export_json(self) -> list[dict[str, Any]]:
        return [json.loads(run.model_dump_json()) for run in self.list_runs()]

    def raw_sqlite_dump(self) -> str:
        """Return every stored text cell. Used by tests to prove secrets never land."""

        chunks: list[str] = []
        for table in ("traces", "trace_spans"):
            rows = self._conn.execute(f"SELECT * FROM {table}").fetchall()
            for row in rows:
                chunks.append(" ".join("" if value is None else str(value) for value in row))
        return "\n".join(chunks)

    def _redact_span(self, span: TraceSpan) -> TraceSpan:
        return span.model_copy(
            update={
                "payload": redact_payload(span.payload, extra_secrets=self._extra_secrets),
                "safety_decision": redact_payload(
                    span.safety_decision, extra_secrets=self._extra_secrets
                )
                if isinstance(span.safety_decision, str)
                else span.safety_decision,
            }
        )

    def _run_from_row(self, row: sqlite3.Row, spans: tuple[TraceSpan, ...]) -> RunTrace:
        return RunTrace(
            run_id=row["run_id"],
            prompt_id=row["prompt_id"],
            prompt_version=row["prompt_version"],
            prompt_hash=row["prompt_hash"],
            model=row["model"],
            fallback_used=bool(row["fallback_used"]),
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            estimated_cost_usd=Decimal(row["estimated_cost_usd"]),
            latency_ms=row["latency_ms"],
            tool_calls=tuple(json.loads(row["tool_calls_json"])),
            safety_decision=row["safety_decision"],
            aborted=bool(row["aborted"]),
            abort_reason=row["abort_reason"],
            spans=spans,
            created_at=_parse_dt(row["created_at"]),
            paper=True,
        )

    def _span_from_row(self, row: sqlite3.Row) -> TraceSpan:
        return TraceSpan(
            span_id=row["span_id"],
            run_id=row["run_id"],
            name=row["name"],
            prompt_id=row["prompt_id"],
            prompt_version=row["prompt_version"],
            prompt_hash=row["prompt_hash"],
            model=row["model"],
            fallback_used=bool(row["fallback_used"]),
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            estimated_cost_usd=Decimal(row["estimated_cost_usd"]),
            latency_ms=row["latency_ms"],
            tool_calls=tuple(json.loads(row["tool_calls_json"])),
            safety_decision=row["safety_decision"],
            payload=json.loads(row["payload_json"]),
            started_at=_parse_dt(row["started_at"]),
            paper=True,
        )
