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
"""


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("Research timestamps must be timezone-aware.")
    return value.isoformat()


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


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
        self._conn.commit()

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
                    target_price, stop_pips, decision_id, trade_id, paper
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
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
