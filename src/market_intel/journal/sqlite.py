"""SQLite persistence adapter.

Zero external server. Default file lives under gitignored `data/`. Unit tests
pass `:memory:`. Every write is keyed so a crashed paper run can resume
without placing a second order.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from market_intel.exceptions import LiveTradingDisabledError
from market_intel.journal.models import (
    JournalDecision,
    JournalTrade,
    OrderIntentStatus,
    OverlayOutcome,
    PaperOrderRecord,
    RunCheckpoint,
    RunStatus,
    TradeStatus,
)
from market_intel.models import Side

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    instrument TEXT,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1)
);

CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    instrument TEXT NOT NULL,
    agent_action TEXT NOT NULL,
    final_action TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    units INTEGER NOT NULL,
    overridden INTEGER NOT NULL,
    overlay_outcome TEXT NOT NULL,
    reasons_json TEXT NOT NULL,
    signal_snapshot_json TEXT NOT NULL,
    intel_snapshot_json TEXT NOT NULL,
    equity TEXT NOT NULL,
    week_start_equity TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prompt_id TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    prompt_hash TEXT NOT NULL DEFAULT '',
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS paper_orders (
    order_row_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    decision_id TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    broker_order_id TEXT,
    instrument TEXT NOT NULL,
    units INTEGER NOT NULL,
    fill_price TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1)
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    decision_id TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    instrument TEXT NOT NULL,
    side TEXT NOT NULL,
    units INTEGER NOT NULL,
    entry_price TEXT,
    exit_price TEXT,
    entry_at TEXT,
    exit_at TEXT,
    stop_pips TEXT,
    risk_amount TEXT,
    pnl TEXT,
    r_multiple TEXT,
    status TEXT NOT NULL,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1)
);
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("Journal timestamps must be timezone-aware.")
    return value.isoformat()


def _parse_dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _dec(value: str | None) -> Decimal | None:
    if value is None:
        return None
    return Decimal(value)


class SqliteTradeJournal:
    """File or in-memory SQLite implementation of TradeJournal."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(SCHEMA)
        self._ensure_prompt_columns()
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteTradeJournal:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _ensure_prompt_columns(self) -> None:
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(decisions)").fetchall()
        }
        for name in ("prompt_id", "prompt_version", "prompt_hash"):
            if name not in columns:
                self._conn.execute(
                    f"ALTER TABLE decisions ADD COLUMN {name} TEXT NOT NULL DEFAULT ''"
                )

    def start_or_resume_run(
        self,
        *,
        idempotency_key: str,
        now: datetime,
        instrument: str,
    ) -> RunCheckpoint:
        existing = self.get_run(idempotency_key)
        if existing is not None:
            return existing
        run_id = str(uuid.uuid4())
        stamp = _iso(now)
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, idempotency_key, status, stage, payload_json, instrument,
                started_at, updated_at, completed_at, paper
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 1)
            """,
            (
                run_id,
                idempotency_key,
                RunStatus.STARTED.value,
                "started",
                "{}",
                instrument,
                stamp,
                stamp,
            ),
        )
        self._conn.commit()
        loaded = self.get_run(idempotency_key)
        assert loaded is not None
        return loaded

    def checkpoint(
        self,
        *,
        idempotency_key: str,
        stage: str,
        payload: dict[str, Any],
        now: datetime,
    ) -> RunCheckpoint:
        run = self.get_run(idempotency_key)
        if run is None:
            raise KeyError(f"Unknown run idempotency key: {idempotency_key}")
        if run.paper is not True:
            raise LiveTradingDisabledError("Journal refuses non-paper runs.")
        self._conn.execute(
            """
            UPDATE runs
            SET status = ?, stage = ?, payload_json = ?, updated_at = ?
            WHERE idempotency_key = ?
            """,
            (
                RunStatus.CHECKPOINTED.value,
                stage,
                json.dumps(payload, default=str),
                _iso(now),
                idempotency_key,
            ),
        )
        self._conn.commit()
        loaded = self.get_run(idempotency_key)
        assert loaded is not None
        return loaded

    def complete_run(self, *, idempotency_key: str, now: datetime) -> RunCheckpoint:
        run = self.get_run(idempotency_key)
        if run is None:
            raise KeyError(f"Unknown run idempotency key: {idempotency_key}")
        stamp = _iso(now)
        self._conn.execute(
            """
            UPDATE runs
            SET status = ?, stage = ?, updated_at = ?, completed_at = ?
            WHERE idempotency_key = ?
            """,
            (RunStatus.COMPLETED.value, "completed", stamp, stamp, idempotency_key),
        )
        self._conn.commit()
        loaded = self.get_run(idempotency_key)
        assert loaded is not None
        return loaded

    def get_run(self, idempotency_key: str) -> RunCheckpoint | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        return RunCheckpoint(
            run_id=row["run_id"],
            idempotency_key=row["idempotency_key"],
            status=RunStatus(row["status"]),
            stage=row["stage"],
            payload=json.loads(row["payload_json"]),
            started_at=_parse_dt(row["started_at"]),  # type: ignore[arg-type]
            updated_at=_parse_dt(row["updated_at"]),  # type: ignore[arg-type]
            completed_at=_parse_dt(row["completed_at"]),
            paper=True,
        )

    def record_decision(self, decision: JournalDecision) -> JournalDecision:
        existing = self.get_decision(decision.idempotency_key)
        if existing is not None:
            return existing
        if decision.paper is not True:
            raise LiveTradingDisabledError("Journal refuses non-paper decisions.")
        self._conn.execute(
            """
            INSERT INTO decisions (
                decision_id, run_id, idempotency_key, instrument, agent_action,
                final_action, allowed, units, overridden, overlay_outcome,
                reasons_json, signal_snapshot_json, intel_snapshot_json,
                equity, week_start_equity, created_at, prompt_id, prompt_version,
                prompt_hash, paper
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                decision.decision_id,
                decision.run_id,
                decision.idempotency_key,
                decision.instrument,
                decision.agent_action.value,
                decision.final_action.value,
                int(decision.allowed),
                decision.units,
                int(decision.overridden),
                decision.overlay_outcome.value,
                json.dumps(list(decision.reasons)),
                json.dumps(decision.signal_snapshot, default=str),
                json.dumps(decision.intel_snapshot, default=str),
                str(decision.equity),
                str(decision.week_start_equity),
                _iso(decision.created_at),
                decision.prompt_id,
                decision.prompt_version,
                decision.prompt_hash,
            ),
        )
        self._conn.commit()
        loaded = self.get_decision(decision.idempotency_key)
        assert loaded is not None
        return loaded

    def get_decision(self, idempotency_key: str) -> JournalDecision | None:
        row = self._conn.execute(
            "SELECT * FROM decisions WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        return self._decision_from_row(row)

    def record_order_intent(self, order: PaperOrderRecord) -> PaperOrderRecord:
        existing = self.get_order(order.idempotency_key)
        if existing is not None:
            return existing
        if order.paper is not True:
            raise LiveTradingDisabledError("Journal refuses non-paper orders.")
        self._conn.execute(
            """
            INSERT INTO paper_orders (
                order_row_id, run_id, decision_id, idempotency_key, broker_order_id,
                instrument, units, fill_price, status, created_at, paper
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                order.order_row_id,
                order.run_id,
                order.decision_id,
                order.idempotency_key,
                order.broker_order_id,
                order.instrument,
                order.units,
                None if order.fill_price is None else str(order.fill_price),
                order.status.value,
                _iso(order.created_at),
            ),
        )
        self._conn.commit()
        loaded = self.get_order(order.idempotency_key)
        assert loaded is not None
        return loaded

    def mark_order_submitted(
        self,
        *,
        idempotency_key: str,
        broker_order_id: str,
        fill_price: Decimal | None,
    ) -> PaperOrderRecord:
        existing = self.get_order(idempotency_key)
        if existing is None:
            raise KeyError(f"Unknown order idempotency key: {idempotency_key}")
        if existing.status is OrderIntentStatus.SUBMITTED and existing.broker_order_id:
            return existing
        self._conn.execute(
            """
            UPDATE paper_orders
            SET broker_order_id = ?, fill_price = ?, status = ?
            WHERE idempotency_key = ?
            """,
            (
                broker_order_id,
                None if fill_price is None else str(fill_price),
                OrderIntentStatus.SUBMITTED.value,
                idempotency_key,
            ),
        )
        self._conn.commit()
        loaded = self.get_order(idempotency_key)
        assert loaded is not None
        return loaded

    def get_order(self, idempotency_key: str) -> PaperOrderRecord | None:
        row = self._conn.execute(
            "SELECT * FROM paper_orders WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        return PaperOrderRecord(
            order_row_id=row["order_row_id"],
            run_id=row["run_id"],
            decision_id=row["decision_id"],
            idempotency_key=row["idempotency_key"],
            broker_order_id=row["broker_order_id"],
            instrument=row["instrument"],
            units=row["units"],
            fill_price=_dec(row["fill_price"]),
            status=OrderIntentStatus(row["status"]),
            created_at=_parse_dt(row["created_at"]),  # type: ignore[arg-type]
            paper=True,
        )

    def record_trade_entry(self, trade: JournalTrade) -> JournalTrade:
        existing = self.get_trade(trade.idempotency_key)
        if existing is not None:
            return existing
        if trade.paper is not True:
            raise LiveTradingDisabledError("Journal refuses non-paper trades.")
        self._conn.execute(
            """
            INSERT INTO trades (
                trade_id, run_id, decision_id, idempotency_key, instrument, side,
                units, entry_price, exit_price, entry_at, exit_at, stop_pips,
                risk_amount, pnl, r_multiple, status, paper
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                trade.trade_id,
                trade.run_id,
                trade.decision_id,
                trade.idempotency_key,
                trade.instrument,
                trade.side.value,
                trade.units,
                None if trade.entry_price is None else str(trade.entry_price),
                None if trade.exit_price is None else str(trade.exit_price),
                None if trade.entry_at is None else _iso(trade.entry_at),
                None if trade.exit_at is None else _iso(trade.exit_at),
                None if trade.stop_pips is None else str(trade.stop_pips),
                None if trade.risk_amount is None else str(trade.risk_amount),
                None if trade.pnl is None else str(trade.pnl),
                None if trade.r_multiple is None else str(trade.r_multiple),
                trade.status.value,
            ),
        )
        self._conn.commit()
        loaded = self.get_trade(trade.idempotency_key)
        assert loaded is not None
        return loaded

    def close_trade(
        self,
        *,
        idempotency_key: str,
        exit_price: Decimal,
        exit_at: datetime,
        pnl: Decimal,
        r_multiple: Decimal,
    ) -> JournalTrade:
        existing = self.get_trade(idempotency_key)
        if existing is None:
            raise KeyError(f"Unknown trade idempotency key: {idempotency_key}")
        if existing.status is TradeStatus.CLOSED:
            return existing
        self._conn.execute(
            """
            UPDATE trades
            SET exit_price = ?, exit_at = ?, pnl = ?, r_multiple = ?, status = ?
            WHERE idempotency_key = ?
            """,
            (
                str(exit_price),
                _iso(exit_at),
                str(pnl),
                str(r_multiple),
                TradeStatus.CLOSED.value,
                idempotency_key,
            ),
        )
        self._conn.commit()
        loaded = self.get_trade(idempotency_key)
        assert loaded is not None
        return loaded

    def get_trade(self, idempotency_key: str) -> JournalTrade | None:
        row = self._conn.execute(
            "SELECT * FROM trades WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        return self._trade_from_row(row)

    def list_closed_trades(self) -> tuple[JournalTrade, ...]:
        rows = self._conn.execute(
            "SELECT * FROM trades WHERE status = ? ORDER BY exit_at ASC, trade_id ASC",
            (TradeStatus.CLOSED.value,),
        ).fetchall()
        return tuple(self._trade_from_row(row) for row in rows)

    def list_trades(self) -> tuple[JournalTrade, ...]:
        rows = self._conn.execute(
            "SELECT * FROM trades ORDER BY entry_at ASC, trade_id ASC"
        ).fetchall()
        return tuple(self._trade_from_row(row) for row in rows)

    def list_open_trades(self) -> tuple[JournalTrade, ...]:
        rows = self._conn.execute(
            "SELECT * FROM trades WHERE status = ? ORDER BY entry_at ASC, trade_id ASC",
            (TradeStatus.OPEN.value,),
        ).fetchall()
        return tuple(self._trade_from_row(row) for row in rows)

    def get_trade_by_client_id(self, client_id: str) -> JournalTrade | None:
        trade = self.get_trade(client_id)
        if trade is not None:
            return trade
        return self.get_trade(f"{client_id}:trade")

    def list_decisions(self) -> tuple[JournalDecision, ...]:
        rows = self._conn.execute(
            "SELECT * FROM decisions ORDER BY created_at ASC, decision_id ASC"
        ).fetchall()
        return tuple(self._decision_from_row(row) for row in rows)

    def latest_equity_marks(self) -> tuple[Decimal, Decimal] | None:
        row = self._conn.execute(
            """
            SELECT week_start_equity, equity
            FROM decisions
            ORDER BY created_at DESC, decision_id DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        return Decimal(row["week_start_equity"]), Decimal(row["equity"])

    def _decision_from_row(self, row: sqlite3.Row) -> JournalDecision:
        return JournalDecision(
            decision_id=row["decision_id"],
            run_id=row["run_id"],
            idempotency_key=row["idempotency_key"],
            instrument=row["instrument"],
            agent_action=Side(row["agent_action"]),
            final_action=Side(row["final_action"]),
            allowed=bool(row["allowed"]),
            units=row["units"],
            overridden=bool(row["overridden"]),
            overlay_outcome=OverlayOutcome(row["overlay_outcome"]),
            reasons=tuple(json.loads(row["reasons_json"])),
            signal_snapshot=json.loads(row["signal_snapshot_json"]),
            intel_snapshot=json.loads(row["intel_snapshot_json"]),
            equity=Decimal(row["equity"]),
            week_start_equity=Decimal(row["week_start_equity"]),
            created_at=_parse_dt(row["created_at"]),  # type: ignore[arg-type]
            prompt_id=row["prompt_id"] if "prompt_id" in row.keys() else "",
            prompt_version=row["prompt_version"] if "prompt_version" in row.keys() else "",
            prompt_hash=row["prompt_hash"] if "prompt_hash" in row.keys() else "",
            paper=True,
        )

    def _trade_from_row(self, row: sqlite3.Row) -> JournalTrade:
        return JournalTrade(
            trade_id=row["trade_id"],
            run_id=row["run_id"],
            decision_id=row["decision_id"],
            idempotency_key=row["idempotency_key"],
            instrument=row["instrument"],
            side=Side(row["side"]),
            units=row["units"],
            entry_price=_dec(row["entry_price"]),
            exit_price=_dec(row["exit_price"]),
            entry_at=_parse_dt(row["entry_at"]),
            exit_at=_parse_dt(row["exit_at"]),
            stop_pips=_dec(row["stop_pips"]),
            risk_amount=_dec(row["risk_amount"]),
            pnl=_dec(row["pnl"]),
            r_multiple=_dec(row["r_multiple"]),
            status=TradeStatus(row["status"]),
            paper=True,
        )
