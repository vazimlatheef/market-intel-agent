"""Module 6: SQLite research store, features, conservative labels, live logging."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import httpx

from market_intel.adapters.oanda import CLIENT_TAG, OandaPracticeAdapter
from market_intel.autotrade import CANDLE_COUNT, run_autotrade_cycle
from market_intel.cli import main
from market_intel.intel.calendar_port import StaticCalendar
from market_intel.ml.backfill import run_ml_backfill
from market_intel.ml.features import (
    FEATURE_VERSION,
    extract_features_for_bar,
    extract_setup_features,
)
from market_intel.ml.labeler import label_setup
from market_intel.ml.models import CandleFeature, FeatureSource, ModelPrediction, OutcomeStatus
from market_intel.ml.sqlite import SqliteResearchStore
from market_intel.ml.status import run_ml_status
from market_intel.models import Candle, MbaCandle, Side
from market_intel.offline import DEMO_ACCOUNT_ID, DEMO_NOW, DEMO_TOKEN, oanda_practice_mock_transport
from market_intel.signals.candles import baseline_candle_signal

NOW = DEMO_NOW
BID = Decimal("1.27000")
ASK = Decimal("1.27020")
PIP = Decimal("0.0001")


def _stamp(index: int, *, origin: datetime | None = None) -> datetime:
    start = origin or (NOW - timedelta(hours=80))
    return start + timedelta(hours=index)


def mid_candles(*, count: int = 70, origin: datetime | None = None) -> tuple[Candle, ...]:
    rows: list[Candle] = []
    for index in range(count):
        close_px = Decimal("1.26000") + (Decimal(index) * Decimal("0.00040"))
        open_px = close_px - Decimal("0.00020")
        high_px = close_px + Decimal("0.00015")
        low_px = open_px - Decimal("0.00010")
        rows.append(
            Candle(
                instrument="GBP_USD",
                granularity="H1",
                time=_stamp(index, origin=origin),
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=1000 + index,
                complete=True,
            )
        )
    last = rows[-1]
    rows[-1] = last.model_copy(update={"low": Decimal("1.26600")})
    return tuple(rows)


def mba_from_mid(
    candle: Candle,
    *,
    spread: Decimal = Decimal("0.00020"),
    bid_low: Decimal | None = None,
    bid_high: Decimal | None = None,
    ask_low: Decimal | None = None,
    ask_high: Decimal | None = None,
) -> MbaCandle:
    half = spread / Decimal("2")
    return MbaCandle(
        instrument=candle.instrument,
        granularity=candle.granularity,
        time=candle.time,
        volume=candle.volume,
        complete=candle.complete,
        mid_open=candle.open,
        mid_high=candle.high,
        mid_low=candle.low,
        mid_close=candle.close,
        bid_open=candle.open - half,
        bid_high=(bid_high if bid_high is not None else candle.high - half),
        bid_low=(bid_low if bid_low is not None else candle.low - half),
        bid_close=candle.close - half,
        ask_open=candle.open + half,
        ask_high=(ask_high if ask_high is not None else candle.high + half),
        ask_low=(ask_low if ask_low is not None else candle.low + half),
        ask_close=candle.close + half,
    )


def mba_payload(rows: tuple[MbaCandle, ...]) -> list[dict]:
    payload = []
    for row in rows:
        payload.append(
            {
                "complete": row.complete,
                "volume": row.volume,
                "time": row.time.isoformat().replace("+00:00", "Z"),
                "mid": {
                    "o": f"{row.mid_open:.5f}",
                    "h": f"{row.mid_high:.5f}",
                    "l": f"{row.mid_low:.5f}",
                    "c": f"{row.mid_close:.5f}",
                },
                "bid": {
                    "o": f"{row.bid_open:.5f}",
                    "h": f"{row.bid_high:.5f}",
                    "l": f"{row.bid_low:.5f}",
                    "c": f"{row.bid_close:.5f}",
                },
                "ask": {
                    "o": f"{row.ask_open:.5f}",
                    "h": f"{row.ask_high:.5f}",
                    "l": f"{row.ask_low:.5f}",
                    "c": f"{row.ask_close:.5f}",
                },
            }
        )
    return payload


def _feature(**overrides) -> CandleFeature:
    payload = dict(
        feature_id="feat-1",
        idempotency_key="GBP_USD|H1|key",
        instrument="GBP_USD",
        timeframe="H1",
        candle_open_time=NOW - timedelta(hours=1),
        decision_time=NOW,
        strategy_name="candle-baseline",
        strategy_version="1.0.0",
        feature_version=FEATURE_VERSION,
        side=Side.BUY,
        source=FeatureSource.BACKTEST,
        features={"direction": 1, "london_hour": 12},
        entry_bid=BID,
        entry_ask=ASK,
        stop_price=Decimal("1.26920"),
        target_price=Decimal("1.27220"),
        stop_pips=Decimal("10"),
    )
    payload.update(overrides)
    return CandleFeature(**payload)


def test_candle_count_covers_sma50() -> None:
    assert CANDLE_COUNT >= 60


def test_extract_features_are_normalized_and_complete() -> None:
    candles = mid_candles()
    features = extract_setup_features(
        candles,
        side=Side.BUY,
        spread_pips=Decimal("2.0"),
        stop_pips=Decimal("10"),
        decision_time=NOW,
    )
    assert features["direction"] == 1
    assert "body_atr" in features
    assert "sma_spread_atr" in features
    assert "close_sma21_atr" in features
    assert "close_sma50_atr" in features
    assert "atr_pips" in features
    assert features["spread_stop_ratio"] == "0.2000"
    from zoneinfo import ZoneInfo

    assert features["london_hour"] == NOW.astimezone(ZoneInfo("Europe/London")).hour
    sell = extract_setup_features(
        candles,
        side=Side.SELL,
        spread_pips=Decimal("2.0"),
        stop_pips=Decimal("10"),
        decision_time=NOW,
    )
    assert sell["direction"] == -1


def test_zero_lookahead_mutating_future_candles_does_not_change_features() -> None:
    candles = list(mid_candles(count=70))
    decision_index = 54
    decision_time = candles[decision_index].time + timedelta(hours=1)
    before = extract_features_for_bar(
        candles,
        bar_index=decision_index,
        side=Side.BUY,
        spread_pips=Decimal("2.0"),
        stop_pips=Decimal("12"),
        decision_time=decision_time,
    )
    for index in range(decision_index + 1, len(candles)):
        future = candles[index]
        candles[index] = future.model_copy(
            update={
                "open": future.open + Decimal("0.05000"),
                "high": future.high + Decimal("0.08000"),
                "low": future.low - Decimal("0.08000"),
                "close": future.close + Decimal("0.05000"),
            }
        )
    after = extract_features_for_bar(
        candles,
        bar_index=decision_index,
        side=Side.BUY,
        spread_pips=Decimal("2.0"),
        stop_pips=Decimal("12"),
        decision_time=decision_time,
    )
    assert before == after


def test_research_store_is_idempotent_and_isolates_labels() -> None:
    store = SqliteResearchStore(":memory:")
    try:
        first = store.record_feature(_feature())
        second = store.record_feature(_feature(feature_id="feat-2"))
        assert first.feature_id == second.feature_id == "feat-1"
        assert len(store.list_features()) == 1
        columns = {
            row[1]
            for row in store._conn.execute("PRAGMA table_info(candle_features)").fetchall()
        }
        assert "label" not in columns
        assert "net_r" not in columns
        outcome = label_setup(
            feature_id=first.feature_id,
            side=Side.BUY,
            instrument="GBP_USD",
            stop_pips=Decimal("10"),
            future_candles=_timeout_future(hit="tp"),
        )
        assert outcome is not None
        store.record_outcome(outcome)
        store.record_outcome(outcome)
        assert len(store.list_outcomes()) == 1
        prediction = ModelPrediction(
            feature_id=first.feature_id,
            model_version="shadow-v0",
            predicted_at=NOW,
            training_cutoff=NOW - timedelta(days=30),
            feature_version=FEATURE_VERSION,
            probability=Decimal("0.61"),
            threshold=Decimal("0.55"),
            would_take=True,
        )
        store.record_prediction(prediction)
        store.record_prediction(prediction)
        loaded = store.get_prediction(first.feature_id, "shadow-v0")
        assert loaded is not None
        assert loaded.would_take is True
        tables = {
            row[0]
            for row in store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"candle_features", "trade_outcomes", "model_predictions"} <= tables
    finally:
        store.close()


def _flat_mba(
    *,
    start: datetime,
    hours: int,
    bid_low: Decimal | None = None,
    bid_high: Decimal | None = None,
    ask_low: Decimal | None = None,
    ask_high: Decimal | None = None,
    bid_open: Decimal = Decimal("1.27000"),
    ask_open: Decimal = Decimal("1.27020"),
) -> MbaCandle:
    mid_open = (bid_open + ask_open) / Decimal("2")
    return MbaCandle(
        instrument="GBP_USD",
        granularity="H1",
        time=start,
        volume=100,
        complete=True,
        mid_open=mid_open,
        mid_high=mid_open + Decimal("0.00010"),
        mid_low=mid_open - Decimal("0.00010"),
        mid_close=mid_open,
        bid_open=bid_open,
        bid_high=bid_high if bid_high is not None else bid_open + Decimal("0.00010"),
        bid_low=bid_low if bid_low is not None else bid_open - Decimal("0.00010"),
        bid_close=bid_open,
        ask_open=ask_open,
        ask_high=ask_high if ask_high is not None else ask_open + Decimal("0.00010"),
        ask_low=ask_low if ask_low is not None else ask_open - Decimal("0.00010"),
        ask_close=ask_open,
    )


def _timeout_future(*, hit: str) -> tuple[MbaCandle, ...]:
    start = NOW
    first_kwargs: dict = {}
    if hit == "tp":
        first_kwargs = {"bid_high": Decimal("1.27300")}
    elif hit == "sl":
        first_kwargs = {"bid_low": Decimal("1.26800")}
    elif hit == "both":
        first_kwargs = {"bid_low": Decimal("1.26800"), "bid_high": Decimal("1.27300")}
    rows = [_flat_mba(start=start, hours=1, **first_kwargs)]
    if hit == "timeout":
        rows = [
            _flat_mba(start=start + timedelta(hours=offset), hours=1)
            for offset in range(48)
        ]
    return tuple(rows)


def test_labeler_buy_uses_next_ask_open_and_bid_exit() -> None:
    outcome = label_setup(
        feature_id="feat-1",
        side=Side.BUY,
        instrument="GBP_USD",
        stop_pips=Decimal("10"),
        future_candles=_timeout_future(hit="tp"),
    )
    assert outcome is not None
    assert outcome.status is OutcomeStatus.TP
    assert outcome.label == 1
    assert outcome.net_r == Decimal("2")
    # Fill is ask open 1.27020; +2R of 10 pips = 1.27220
    assert outcome.exit_price == Decimal("1.27220")


def test_labeler_sell_uses_next_bid_open_and_ask_exit() -> None:
    bar = _flat_mba(
        start=NOW,
        hours=1,
        ask_low=Decimal("1.26700"),
        bid_open=Decimal("1.27000"),
        ask_open=Decimal("1.27020"),
    )
    outcome = label_setup(
        feature_id="feat-sell",
        side=Side.SELL,
        instrument="GBP_USD",
        stop_pips=Decimal("10"),
        future_candles=(bar,),
    )
    assert outcome is not None
    assert outcome.status is OutcomeStatus.TP
    # Fill is bid open 1.27000; -2R of 10 pips = 1.26800
    assert outcome.exit_price == Decimal("1.26800")


def test_labeler_conservative_sl_first_when_both_touched() -> None:
    outcome = label_setup(
        feature_id="feat-both",
        side=Side.BUY,
        instrument="GBP_USD",
        stop_pips=Decimal("10"),
        future_candles=_timeout_future(hit="both"),
    )
    assert outcome is not None
    assert outcome.status is OutcomeStatus.SL
    assert outcome.label == 0
    assert outcome.net_r == Decimal("-1")
    assert outcome.exit_price == Decimal("1.26920")


def test_labeler_timeout_records_mark_to_market_r() -> None:
    future = _timeout_future(hit="timeout")
    outcome = label_setup(
        feature_id="feat-time",
        side=Side.BUY,
        instrument="GBP_USD",
        stop_pips=Decimal("10"),
        future_candles=future,
    )
    assert outcome is not None
    assert outcome.status is OutcomeStatus.TIMEOUT
    assert outcome.label == 0
    # Flat bid close 1.27000 vs ask fill 1.27020 = -0.2R
    assert outcome.net_r == Decimal("-0.2000")
    incomplete = label_setup(
        feature_id="feat-time",
        side=Side.BUY,
        instrument="GBP_USD",
        stop_pips=Decimal("10"),
        future_candles=future[:10],
    )
    assert incomplete is None


def _mba_history_for_backfill() -> tuple[MbaCandle, ...]:
    origin = NOW - timedelta(hours=80)
    mids = mid_candles(count=80, origin=origin)
    rows = [mba_from_mid(candle) for candle in mids]
    # After the last pullback bar, add a quiet tail so labels can resolve or timeout.
    last_time = rows[-1].time
    for offset in range(1, 52):
        quiet = Candle(
            instrument="GBP_USD",
            granularity="H1",
            time=last_time + timedelta(hours=offset),
            open=Decimal("1.27500"),
            high=Decimal("1.27510"),
            low=Decimal("1.27490"),
            close=Decimal("1.27500"),
            volume=100,
            complete=True,
        )
        rows.append(mba_from_mid(quiet))
    return tuple(rows)


def _backfill_transport(candles: tuple[MbaCandle, ...]) -> httpx.MockTransport:
    rows = mba_payload(candles)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v3/accounts" and request.method == "GET":
            return httpx.Response(200, json={"accounts": [{"id": DEMO_ACCOUNT_ID}]})
        if path.endswith("/candles") and request.method == "GET":
            assert request.url.params.get("price") == "MBA"
            return httpx.Response(
                200,
                json={"instrument": "GBP_USD", "granularity": "H1", "candles": rows},
            )
        return httpx.Response(404, json={"errorMessage": f"unmocked {path}"})

    return httpx.MockTransport(handler)


def test_ml_backfill_writes_features_and_outcomes_idempotently(tmp_path: Path) -> None:
    research = tmp_path / "research.sqlite"
    candles = _mba_history_for_backfill()
    transport = _backfill_transport(candles)
    first = run_ml_backfill(
        days=10,
        research_file=str(research),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=transport,
        now=NOW,
        out=lambda _line: None,
    )
    assert first == 0
    store = SqliteResearchStore(research)
    try:
        features = store.list_features(source="backtest")
        outcomes = store.list_outcomes()
        assert features
        assert all(item.source is FeatureSource.BACKTEST for item in features)
        assert outcomes
        feature_count = len(features)
        outcome_count = len(outcomes)
    finally:
        store.close()

    second = run_ml_backfill(
        days=10,
        research_file=str(research),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=transport,
        now=NOW,
        out=lambda _line: None,
    )
    assert second == 0
    store = SqliteResearchStore(research)
    try:
        assert len(store.list_features(source="backtest")) == feature_count
        assert len(store.list_outcomes()) == outcome_count
    finally:
        store.close()


def test_ml_backfill_rejects_live_url(tmp_path: Path) -> None:
    code = run_ml_backfill(
        days=10,
        research_file=str(tmp_path / "research.sqlite"),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=_backfill_transport(_mba_history_for_backfill()),
        now=NOW,
        base_url="https://api-fxtrade.oanda.com",
        out=lambda _line: None,
    )
    assert code == 1


def test_ml_status_prints_counts(tmp_path: Path) -> None:
    research = tmp_path / "research.sqlite"
    store = SqliteResearchStore(research)
    try:
        feature = store.record_feature(_feature())
        outcome = label_setup(
            feature_id=feature.feature_id,
            side=Side.BUY,
            instrument="GBP_USD",
            stop_pips=Decimal("10"),
            future_candles=_timeout_future(hit="sl"),
        )
        assert outcome is not None
        store.record_outcome(outcome)
    finally:
        store.close()
    lines: list[str] = []
    assert run_ml_status(research_file=str(research), out=lines.append) == 0
    text = "\n".join(lines)
    assert "Features" in text
    assert "backtest=1" in text
    assert "TP / SL / TIME" in text
    assert "Win rate" in text


def _pullback_rows() -> list[dict]:
    origin = NOW - timedelta(hours=61)
    rows: list[dict] = []
    for index in range(60):
        close_px = Decimal("1.26000") + (Decimal(index) * Decimal("0.00040"))
        open_px = close_px - Decimal("0.00020")
        high_px = close_px + Decimal("0.00015")
        low_px = open_px - Decimal("0.00010")
        stamp = origin + timedelta(hours=index)
        rows.append(
            {
                "complete": True,
                "volume": 1000 + index,
                "time": stamp.isoformat().replace("+00:00", "Z"),
                "mid": {
                    "o": f"{open_px:.5f}",
                    "h": f"{high_px:.5f}",
                    "l": f"{low_px:.5f}",
                    "c": f"{close_px:.5f}",
                },
            }
        )
    rows[-1]["mid"]["l"] = "1.26600"
    last_close = Decimal(rows[-1]["mid"]["c"])
    rows.append(
        {
            "complete": False,
            "volume": 12,
            "time": (origin + timedelta(hours=60)).isoformat().replace("+00:00", "Z"),
            "mid": {
                "o": f"{last_close:.5f}",
                "h": f"{last_close + Decimal('0.01000'):.5f}",
                "l": f"{last_close - Decimal('0.01000'):.5f}",
                "c": f"{last_close + Decimal('0.00900'):.5f}",
            },
        }
    )
    return rows


def test_autotrade_logs_demo_candidate_including_blocked_open_trade(tmp_path: Path) -> None:
    candles = tuple(
        Candle(
            instrument="GBP_USD",
            granularity="H1",
            time=datetime.fromisoformat(row["time"].replace("Z", "+00:00")),
            open=Decimal(row["mid"]["o"]),
            high=Decimal(row["mid"]["h"]),
            low=Decimal(row["mid"]["l"]),
            close=Decimal(row["mid"]["c"]),
            volume=int(row["volume"]),
            complete=bool(row["complete"]),
        )
        for row in _pullback_rows()
    )
    assert baseline_candle_signal(candles, instrument="GBP_USD", now=NOW).action is Side.BUY

    research = tmp_path / "research.sqlite"
    captured: list[dict] = []
    placed = run_autotrade_cycle(
        journal_file=str(tmp_path / "journal.sqlite"),
        research_file=str(research),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=oanda_practice_mock_transport(
            candles=_pullback_rows(),
            captured_orders=captured,
        ),
        calendar=StaticCalendar(()),
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP",
        out=lambda _line: None,
    )
    assert placed.decision == "TRADE"
    store = SqliteResearchStore(research)
    try:
        logged = store.list_features(source="demo")
        assert len(logged) == 1
        assert logged[0].side is Side.BUY
        assert logged[0].decision_id
        assert logged[0].trade_id
        assert logged[0].features["direction"] == 1
    finally:
        store.close()

    blocked_research = tmp_path / "research-blocked.sqlite"
    open_trades = [
        {
            "id": "77",
            "instrument": "GBP_USD",
            "price": "1.27020",
            "openTime": "2026-03-12T10:00:00Z",
            "initialUnits": "500",
            "currentUnits": "500",
            "state": "OPEN",
            "realizedPL": "0",
            "clientExtensions": {"id": "already-open", "tag": CLIENT_TAG, "comment": ""},
        }
    ]
    blocked = run_autotrade_cycle(
        journal_file=str(tmp_path / "journal-blocked.sqlite"),
        research_file=str(blocked_research),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=oanda_practice_mock_transport(
            candles=_pullback_rows(),
            open_trades=open_trades,
        ),
        calendar=StaticCalendar(()),
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP-blocked",
        out=lambda _line: None,
    )
    assert blocked.decision == "BLOCKED"
    store = SqliteResearchStore(blocked_research)
    try:
        logged = store.list_features(source="demo")
        assert len(logged) == 1
        assert logged[0].trade_id is None
        assert logged[0].decision_id
    finally:
        store.close()

    rerun = run_autotrade_cycle(
        journal_file=str(tmp_path / "journal.sqlite"),
        research_file=str(research),
        api_token=DEMO_TOKEN,
        account_id=DEMO_ACCOUNT_ID,
        transport=oanda_practice_mock_transport(candles=_pullback_rows(), open_trades=[]),
        calendar=StaticCalendar(()),
        now=NOW,
        enabled=True,
        kill_switch_path=tmp_path / "STOP",
        out=lambda _line: None,
    )
    assert rerun.skipped_duplicate is True
    store = SqliteResearchStore(research)
    try:
        assert len(store.list_features(source="demo")) == 1
    finally:
        store.close()


def test_cli_ml_status(tmp_path: Path, capsys) -> None:
    research = tmp_path / "cli-research.sqlite"
    SqliteResearchStore(research).close()
    assert main(["ml-status", "--research", str(research)]) == 0
    output = capsys.readouterr().out
    assert "ML research status" in output
    assert "Win rate" in output


def test_mba_adapter_parses_bid_ask(tmp_path: Path) -> None:
    del tmp_path
    candles = tuple(mba_from_mid(item) for item in mid_candles(count=3))
    adapter = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=_backfill_transport(candles),
    )
    try:
        rows = adapter.get_mba_candles(
            "GBP_USD",
            "H1",
            start=NOW - timedelta(days=1),
            end=NOW + timedelta(days=1),
        )
    finally:
        adapter.close()
    assert rows
    assert rows[0].ask_close > rows[0].bid_close


def test_research_db_default_is_separate_from_journal(monkeypatch, tmp_path: Path) -> None:
    from market_intel.config import research_db_path

    monkeypatch.delenv("MARKET_INTEL_RESEARCH_DB_PATH", raising=False)
    path = research_db_path()
    assert path.endswith("research.sqlite")
    assert "journal.sqlite" not in path
    override = research_db_path(tmp_path / "custom.sqlite")
    assert override.endswith("custom.sqlite")


def test_sqlite_file_created_under_tmp(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "research.sqlite"
    store = SqliteResearchStore(path)
    store.close()
    assert path.exists()
    conn = sqlite3.connect(path)
    try:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    assert "candle_features" in names
