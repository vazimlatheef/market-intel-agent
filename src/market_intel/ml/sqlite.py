"""SQLite adapter for the ML research store.

Default file is `~/.market-intel/research.sqlite`, separate from the trade
journal so a long backfill never locks `journal.sqlite`. Tests pass `:memory:`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from market_intel.ml.models import (
    CandleFeature,
    FeatureSource,
    ModelPrediction,
    OutcomeStatus,
    ResearchStatus,
    TradeOutcome,
)
from market_intel.models import Side
from market_intel.shadow.invariants import is_legacy_shadow_version, require_shadow_invariants
from market_intel.shadow.models import ShadowTrade, ShadowTradeStatus

SCHEMA = """
CREATE TABLE IF NOT EXISTS candle_features (
    feature_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    instrument TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    candle_open_time TEXT NOT NULL,
    decision_time TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    side TEXT NOT NULL,
    source TEXT NOT NULL,
    features_json TEXT NOT NULL,
    entry_bid TEXT NOT NULL,
    entry_ask TEXT NOT NULL,
    stop_price TEXT NOT NULL,
    target_price TEXT NOT NULL,
    stop_pips TEXT NOT NULL,
    decision_id TEXT,
    trade_id TEXT,
    minutes_to_nearest_news REAL,
    in_news_blackout_30m INTEGER,
    in_news_blackout_15m INTEGER,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1),
    UNIQUE (
        instrument, timeframe, candle_open_time, strategy_name,
        strategy_version, feature_version, side, source
    )
);

CREATE TABLE IF NOT EXISTS trade_outcomes (
    feature_id TEXT NOT NULL,
    label_version TEXT NOT NULL,
    status TEXT NOT NULL,
    label INTEGER NOT NULL CHECK (label IN (0, 1)),
    exit_time TEXT NOT NULL,
    exit_price TEXT NOT NULL,
    net_r TEXT NOT NULL,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1),
    PRIMARY KEY (feature_id, label_version),
    FOREIGN KEY (feature_id) REFERENCES candle_features(feature_id)
);

CREATE TABLE IF NOT EXISTS model_predictions (
    feature_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    training_cutoff TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    probability TEXT NOT NULL,
    threshold TEXT NOT NULL,
    would_take INTEGER NOT NULL,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1),
    PRIMARY KEY (feature_id, model_version),
    FOREIGN KEY (feature_id) REFERENCES candle_features(feature_id)
);

CREATE TABLE IF NOT EXISTS shadow_trades (
    trade_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    strategy_name TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    instrument TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    candle_open_time TEXT NOT NULL,
    decision_time TEXT NOT NULL,
    side TEXT NOT NULL,
    status TEXT NOT NULL,
    entry_time TEXT NOT NULL,
    entry_price TEXT NOT NULL,
    entry_bid TEXT NOT NULL,
    entry_ask TEXT NOT NULL,
    stop_price TEXT NOT NULL,
    target_price TEXT NOT NULL,
    stop_pips TEXT NOT NULL,
    spread_pips TEXT NOT NULL,
    spread_cost_r TEXT NOT NULL,
    virtual_equity TEXT NOT NULL,
    risk_fraction TEXT NOT NULL,
    units INTEGER NOT NULL,
    exit_time TEXT,
    exit_price TEXT,
    net_r TEXT,
    minutes_to_nearest_news REAL,
    in_news_blackout_30m INTEGER,
    in_news_blackout_15m INTEGER,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1),
    UNIQUE (strategy_name, candle_open_time)
);

CREATE TABLE IF NOT EXISTS leverage_simulations (
    sim_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    source_trade_id TEXT NOT NULL,
    tier TEXT NOT NULL,
    entry_time TEXT NOT NULL,
    exit_time TEXT,
    net_r TEXT NOT NULL,
    equity_before TEXT NOT NULL,
    equity_after TEXT NOT NULL,
    pnl_gbp TEXT NOT NULL,
    risk_fraction TEXT NOT NULL,
    units INTEGER NOT NULL,
    notional_gbp TEXT NOT NULL,
    leverage_used TEXT NOT NULL,
    margin_required TEXT NOT NULL,
    stop_pips TEXT NOT NULL,
    margin_call INTEGER NOT NULL,
    blown_up INTEGER NOT NULL,
    minutes_to_nearest_news REAL,
    in_news_blackout_30m INTEGER,
    in_news_blackout_15m INTEGER,
    paper INTEGER NOT NULL DEFAULT 1 CHECK (paper = 1),
    UNIQUE (source, source_trade_id, tier)
);
"""

_NEWS_COLUMNS = (
    ("minutes_to_nearest_news", "REAL"),
    ("in_news_blackout_30m", "INTEGER"),
    ("in_news_blackout_15m", "INTEGER"),
)


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("Research timestamps must be timezone-aware.")
    return value.isoformat()


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _optional_decimal(value: object) -> Decimal | None:
    if value is None or value == "":
        return None
    return Decimal(str(value))


def _optional_bool(value: object) -> bool | None:
    if value is None or value == "":
        return None
    return bool(int(value))


def _bool_to_sql(value: bool | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _row_get(row: sqlite3.Row, name: str) -> object:
    try:
        return row[name]
    except (IndexError, KeyError):
        return None


def _shadow_from_row(row: sqlite3.Row) -> ShadowTrade:
    return ShadowTrade(
        trade_id=row["trade_id"],
        idempotency_key=row["idempotency_key"],
        strategy_name=row["strategy_name"],
        strategy_version=row["strategy_version"],
        instrument=row["instrument"],
        timeframe=row["timeframe"],
        candle_open_time=_parse_dt(row["candle_open_time"]),
        decision_time=_parse_dt(row["decision_time"]),
        side=Side(row["side"]),
        status=ShadowTradeStatus(row["status"]),
        entry_time=_parse_dt(row["entry_time"]),
        entry_price=Decimal(row["entry_price"]),
        entry_bid=Decimal(row["entry_bid"]),
        entry_ask=Decimal(row["entry_ask"]),
        stop_price=Decimal(row["stop_price"]),
        target_price=Decimal(row["target_price"]),
        stop_pips=Decimal(row["stop_pips"]),
        spread_pips=Decimal(row["spread_pips"]),
        spread_cost_r=Decimal(row["spread_cost_r"]),
        virtual_equity=Decimal(row["virtual_equity"]),
        risk_fraction=Decimal(row["risk_fraction"]),
        units=int(row["units"]),
        exit_time=_parse_dt(row["exit_time"]) if row["exit_time"] else None,
        exit_price=Decimal(row["exit_price"]) if row["exit_price"] else None,
        net_r=Decimal(row["net_r"]) if row["net_r"] not in (None, "") else None,
        minutes_to_nearest_news=_optional_decimal(_row_get(row, "minutes_to_nearest_news")),
        in_news_blackout_30m=_optional_bool(_row_get(row, "in_news_blackout_30m")),
        in_news_blackout_15m=_optional_bool(_row_get(row, "in_news_blackout_15m")),
        paper=True,
    )


class SqliteResearchStore:
    """File or in-memory SQLite implementation of ResearchStore."""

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
        self._migrate_news_columns()
        self._conn.commit()

    def _table_columns(self, table: str) -> set[str]:
        return {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}

    def _migrate_news_columns(self) -> None:
        """Add nullable news tags to existing research files without dropping rows."""

        for table in ("candle_features", "shadow_trades"):
            columns = self._table_columns(table)
            if not columns:
                continue
            for name, decl in _NEWS_COLUMNS:
                if name not in columns:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteResearchStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def record_feature(self, feature: CandleFeature) -> CandleFeature:
        existing = self.get_feature_by_key(feature.idempotency_key)
        if existing is not None:
            return existing
        try:
            self._conn.execute(
                """
                INSERT INTO candle_features (
                    feature_id, idempotency_key, instrument, timeframe, candle_open_time,
                    decision_time, strategy_name, strategy_version, feature_version,
                    side, source, features_json, entry_bid, entry_ask, stop_price,
                    target_price, stop_pips, decision_id, trade_id,
                    minutes_to_nearest_news, in_news_blackout_30m, in_news_blackout_15m, paper
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    feature.feature_id,
                    feature.idempotency_key,
                    feature.instrument,
                    feature.timeframe,
                    _iso(feature.candle_open_time),
                    _iso(feature.decision_time),
                    feature.strategy_name,
                    feature.strategy_version,
                    feature.feature_version,
                    feature.side.value,
                    feature.source.value,
                    json.dumps(feature.features, default=str),
                    str(feature.entry_bid),
                    str(feature.entry_ask),
                    str(feature.stop_price),
                    str(feature.target_price),
                    str(feature.stop_pips),
                    feature.decision_id,
                    feature.trade_id,
                    None if feature.minutes_to_nearest_news is None else str(feature.minutes_to_nearest_news),
                    _bool_to_sql(feature.in_news_blackout_30m),
                    _bool_to_sql(feature.in_news_blackout_15m),
                ),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            loaded = self.get_feature_by_key(feature.idempotency_key)
            if loaded is not None:
                return loaded
            raise
        loaded = self.get_feature(feature.feature_id)
        assert loaded is not None
        return loaded

    def get_feature(self, feature_id: str) -> CandleFeature | None:
        row = self._conn.execute(
            "SELECT * FROM candle_features WHERE feature_id = ?",
            (feature_id,),
        ).fetchone()
        if row is None:
            return None
        return self._feature_from_row(row)

    def get_feature_by_key(self, idempotency_key: str) -> CandleFeature | None:
        row = self._conn.execute(
            "SELECT * FROM candle_features WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        return self._feature_from_row(row)

    def list_features(self, *, source: str | None = None) -> tuple[CandleFeature, ...]:
        if source is None:
            rows = self._conn.execute(
                "SELECT * FROM candle_features ORDER BY candle_open_time ASC, feature_id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM candle_features
                WHERE source = ?
                ORDER BY candle_open_time ASC, feature_id ASC
                """,
                (source,),
            ).fetchall()
        return tuple(self._feature_from_row(row) for row in rows)

    def record_outcome(self, outcome: TradeOutcome) -> TradeOutcome:
        existing = self.get_outcome(outcome.feature_id, outcome.label_version)
        if existing is not None:
            return existing
        self._conn.execute(
            """
            INSERT INTO trade_outcomes (
                feature_id, label_version, status, label, exit_time, exit_price, net_r, paper
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                outcome.feature_id,
                outcome.label_version,
                outcome.status.value,
                int(outcome.label),
                _iso(outcome.exit_time),
                str(outcome.exit_price),
                str(outcome.net_r),
            ),
        )
        self._conn.commit()
        loaded = self.get_outcome(outcome.feature_id, outcome.label_version)
        assert loaded is not None
        return loaded

    def get_outcome(self, feature_id: str, label_version: str) -> TradeOutcome | None:
        row = self._conn.execute(
            """
            SELECT * FROM trade_outcomes
            WHERE feature_id = ? AND label_version = ?
            """,
            (feature_id, label_version),
        ).fetchone()
        if row is None:
            return None
        return self._outcome_from_row(row)

    def list_outcomes(self, *, label_version: str | None = None) -> tuple[TradeOutcome, ...]:
        if label_version is None:
            rows = self._conn.execute(
                "SELECT * FROM trade_outcomes ORDER BY exit_time ASC, feature_id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM trade_outcomes
                WHERE label_version = ?
                ORDER BY exit_time ASC, feature_id ASC
                """,
                (label_version,),
            ).fetchall()
        return tuple(self._outcome_from_row(row) for row in rows)

    def record_prediction(self, prediction: ModelPrediction) -> ModelPrediction:
        existing = self.get_prediction(prediction.feature_id, prediction.model_version)
        if existing is not None:
            return existing
        self._conn.execute(
            """
            INSERT INTO model_predictions (
                feature_id, model_version, predicted_at, training_cutoff, feature_version,
                probability, threshold, would_take, paper
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                prediction.feature_id,
                prediction.model_version,
                _iso(prediction.predicted_at),
                _iso(prediction.training_cutoff),
                prediction.feature_version,
                str(prediction.probability),
                str(prediction.threshold),
                int(prediction.would_take),
            ),
        )
        self._conn.commit()
        loaded = self.get_prediction(prediction.feature_id, prediction.model_version)
        assert loaded is not None
        return loaded

    def get_prediction(self, feature_id: str, model_version: str) -> ModelPrediction | None:
        row = self._conn.execute(
            """
            SELECT * FROM model_predictions
            WHERE feature_id = ? AND model_version = ?
            """,
            (feature_id, model_version),
        ).fetchone()
        if row is None:
            return None
        return ModelPrediction(
            feature_id=row["feature_id"],
            model_version=row["model_version"],
            predicted_at=_parse_dt(row["predicted_at"]),
            training_cutoff=_parse_dt(row["training_cutoff"]),
            feature_version=row["feature_version"],
            probability=Decimal(row["probability"]),
            threshold=Decimal(row["threshold"]),
            would_take=bool(row["would_take"]),
            paper=True,
        )

    def status(self, *, research_path: str = "") -> ResearchStatus:
        features = self.list_features()
        outcomes = self.list_outcomes()
        by_source: dict[str, int] = {}
        for feature in features:
            by_source[feature.source.value] = by_source.get(feature.source.value, 0) + 1
        tp = sum(1 for item in outcomes if item.status is OutcomeStatus.TP)
        sl = sum(1 for item in outcomes if item.status is OutcomeStatus.SL)
        timeout = sum(1 for item in outcomes if item.status is OutcomeStatus.TIMEOUT)
        labeled = len(outcomes)
        wins = sum(1 for item in outcomes if item.label == 1)
        win_rate = (Decimal(wins) / Decimal(labeled)) if labeled else Decimal("0")
        prediction_count = self._conn.execute(
            "SELECT COUNT(*) AS n FROM model_predictions"
        ).fetchone()["n"]
        labeled_ids = {item.feature_id for item in outcomes}
        unlabeled = sum(1 for feature in features if feature.feature_id not in labeled_ids)
        return ResearchStatus(
            research_path=research_path or self.path,
            features_total=len(features),
            features_by_source=by_source,
            labeled_outcomes=labeled,
            tp=tp,
            sl=sl,
            timeout=timeout,
            win_rate=win_rate,
            unlabeled_features=unlabeled,
            predictions=int(prediction_count),
        )

    def _feature_from_row(self, row: sqlite3.Row) -> CandleFeature:
        return CandleFeature(
            feature_id=row["feature_id"],
            idempotency_key=row["idempotency_key"],
            instrument=row["instrument"],
            timeframe=row["timeframe"],
            candle_open_time=_parse_dt(row["candle_open_time"]),
            decision_time=_parse_dt(row["decision_time"]),
            strategy_name=row["strategy_name"],
            strategy_version=row["strategy_version"],
            feature_version=row["feature_version"],
            side=Side(row["side"]),
            source=FeatureSource(row["source"]),
            features=json.loads(row["features_json"]),
            entry_bid=Decimal(row["entry_bid"]),
            entry_ask=Decimal(row["entry_ask"]),
            stop_price=Decimal(row["stop_price"]),
            target_price=Decimal(row["target_price"]),
            stop_pips=Decimal(row["stop_pips"]),
            decision_id=row["decision_id"],
            trade_id=row["trade_id"],
            minutes_to_nearest_news=_optional_decimal(_row_get(row, "minutes_to_nearest_news")),
            in_news_blackout_30m=_optional_bool(_row_get(row, "in_news_blackout_30m")),
            in_news_blackout_15m=_optional_bool(_row_get(row, "in_news_blackout_15m")),
            paper=True,
        )

    def _outcome_from_row(self, row: sqlite3.Row) -> TradeOutcome:
        return TradeOutcome(
            feature_id=row["feature_id"],
            label_version=row["label_version"],
            status=OutcomeStatus(row["status"]),
            label=int(row["label"]),  # type: ignore[arg-type]
            exit_time=_parse_dt(row["exit_time"]),
            exit_price=Decimal(row["exit_price"]),
            net_r=Decimal(row["net_r"]),
            paper=True,
        )

    def record_shadow_trade(self, trade: ShadowTrade) -> ShadowTrade:
        existing = self.get_shadow_trade_by_key(trade.idempotency_key)
        if existing is not None:
            return existing
        if not is_legacy_shadow_version(trade.strategy_version):
            require_shadow_invariants(trade)
        try:
            self._conn.execute(
                """
                INSERT INTO shadow_trades (
                    trade_id, idempotency_key, strategy_name, strategy_version,
                    instrument, timeframe, candle_open_time, decision_time, side,
                    status, entry_time, entry_price, entry_bid, entry_ask,
                    stop_price, target_price, stop_pips, spread_pips, spread_cost_r,
                    virtual_equity, risk_fraction, units, exit_time, exit_price,
                    net_r, minutes_to_nearest_news, in_news_blackout_30m,
                    in_news_blackout_15m, paper
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    trade.trade_id,
                    trade.idempotency_key,
                    trade.strategy_name,
                    trade.strategy_version,
                    trade.instrument,
                    trade.timeframe,
                    _iso(trade.candle_open_time),
                    _iso(trade.decision_time),
                    trade.side.value,
                    trade.status.value,
                    _iso(trade.entry_time),
                    str(trade.entry_price),
                    str(trade.entry_bid),
                    str(trade.entry_ask),
                    str(trade.stop_price),
                    str(trade.target_price),
                    str(trade.stop_pips),
                    str(trade.spread_pips),
                    str(trade.spread_cost_r),
                    str(trade.virtual_equity),
                    str(trade.risk_fraction),
                    trade.units,
                    None if trade.exit_time is None else _iso(trade.exit_time),
                    None if trade.exit_price is None else str(trade.exit_price),
                    None if trade.net_r is None else str(trade.net_r),
                    None if trade.minutes_to_nearest_news is None else str(trade.minutes_to_nearest_news),
                    _bool_to_sql(trade.in_news_blackout_30m),
                    _bool_to_sql(trade.in_news_blackout_15m),
                ),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            loaded = self.get_shadow_trade_by_key(trade.idempotency_key)
            if loaded is not None:
                return loaded
            raise
        loaded = self.get_shadow_trade(trade.trade_id)
        assert loaded is not None
        return loaded

    def get_shadow_trade(self, trade_id: str) -> ShadowTrade | None:
        row = self._conn.execute(
            "SELECT * FROM shadow_trades WHERE trade_id = ?",
            (trade_id,),
        ).fetchone()
        if row is None:
            return None
        return _shadow_from_row(row)

    def get_shadow_trade_by_key(self, idempotency_key: str) -> ShadowTrade | None:
        row = self._conn.execute(
            "SELECT * FROM shadow_trades WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        return _shadow_from_row(row)

    def list_shadow_trades(self, *, strategy_name: str | None = None) -> tuple[ShadowTrade, ...]:
        if strategy_name is None:
            rows = self._conn.execute(
                "SELECT * FROM shadow_trades ORDER BY candle_open_time ASC, strategy_name ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM shadow_trades
                WHERE strategy_name = ?
                ORDER BY candle_open_time ASC, trade_id ASC
                """,
                (strategy_name,),
            ).fetchall()
        return tuple(_shadow_from_row(row) for row in rows)

    def list_open_shadow_trades(
        self,
        *,
        strategy_name: str | None = None,
    ) -> tuple[ShadowTrade, ...]:
        trades = self.list_shadow_trades(strategy_name=strategy_name)
        return tuple(trade for trade in trades if trade.status is ShadowTradeStatus.OPEN)

    def close_shadow_trade(self, trade: ShadowTrade) -> ShadowTrade:
        existing = self.get_shadow_trade(trade.trade_id)
        if existing is None:
            raise KeyError(f"Unknown shadow trade {trade.trade_id}")
        if existing.status is not ShadowTradeStatus.OPEN:
            return existing
        self._conn.execute(
            """
            UPDATE shadow_trades
            SET status = ?, exit_time = ?, exit_price = ?, net_r = ?
            WHERE trade_id = ? AND status = 'OPEN'
            """,
            (
                trade.status.value,
                None if trade.exit_time is None else _iso(trade.exit_time),
                None if trade.exit_price is None else str(trade.exit_price),
                None if trade.net_r is None else str(trade.net_r),
                trade.trade_id,
            ),
        )
        self._conn.commit()
        loaded = self.get_shadow_trade(trade.trade_id)
        assert loaded is not None
        return loaded

    def replace_leverage_simulations(self, rows: tuple[object, ...]) -> None:
        """Replace persisted leverage rows so a report rerun stays idempotent."""

        from market_intel.leverage.models import LeverageTradeSim

        self._conn.execute("DELETE FROM leverage_simulations")
        for item in rows:
            row = item if isinstance(item, LeverageTradeSim) else LeverageTradeSim.model_validate(item)
            self._conn.execute(
                """
                INSERT INTO leverage_simulations (
                    sim_id, source, strategy_name, source_trade_id, tier, entry_time,
                    exit_time, net_r, equity_before, equity_after, pnl_gbp, risk_fraction,
                    units, notional_gbp, leverage_used, margin_required, stop_pips,
                    margin_call, blown_up, minutes_to_nearest_news, in_news_blackout_30m,
                    in_news_blackout_15m, paper
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    row.sim_id,
                    row.source,
                    row.strategy_name,
                    row.source_trade_id,
                    row.tier,
                    _iso(row.entry_time),
                    None if row.exit_time is None else _iso(row.exit_time),
                    str(row.net_r),
                    str(row.equity_before),
                    str(row.equity_after),
                    str(row.pnl_gbp),
                    str(row.risk_fraction),
                    row.units,
                    str(row.notional_gbp),
                    str(row.leverage_used),
                    str(row.margin_required),
                    str(row.stop_pips),
                    int(row.margin_call),
                    int(row.blown_up),
                    None if row.minutes_to_nearest_news is None else str(row.minutes_to_nearest_news),
                    _bool_to_sql(row.in_news_blackout_30m),
                    _bool_to_sql(row.in_news_blackout_15m),
                ),
            )
        self._conn.commit()

    def list_leverage_simulations(self) -> tuple[object, ...]:
        from market_intel.leverage.models import LeverageTradeSim

        rows = self._conn.execute(
            """
            SELECT * FROM leverage_simulations
            ORDER BY strategy_name ASC, tier ASC, entry_time ASC
            """
        ).fetchall()
        loaded_rows: list[LeverageTradeSim] = []
        for row in rows:
            loaded_rows.append(
                LeverageTradeSim(
                    sim_id=row["sim_id"],
                    source=row["source"],
                    strategy_name=row["strategy_name"],
                    source_trade_id=row["source_trade_id"],
                    tier=row["tier"],
                    entry_time=_parse_dt(row["entry_time"]),
                    exit_time=_parse_dt(row["exit_time"]) if row["exit_time"] else None,
                    net_r=Decimal(row["net_r"]),
                    equity_before=Decimal(row["equity_before"]),
                    equity_after=Decimal(row["equity_after"]),
                    pnl_gbp=Decimal(row["pnl_gbp"]),
                    risk_fraction=Decimal(row["risk_fraction"]),
                    units=int(row["units"]),
                    notional_gbp=Decimal(row["notional_gbp"]),
                    leverage_used=Decimal(row["leverage_used"]),
                    margin_required=Decimal(row["margin_required"]),
                    stop_pips=Decimal(row["stop_pips"]),
                    margin_call=bool(row["margin_call"]),
                    blown_up=bool(row["blown_up"]),
                    minutes_to_nearest_news=_optional_decimal(row["minutes_to_nearest_news"]),
                    in_news_blackout_30m=_optional_bool(row["in_news_blackout_30m"]),
                    in_news_blackout_15m=_optional_bool(row["in_news_blackout_15m"]),
                )
            )
        return tuple(loaded_rows)
