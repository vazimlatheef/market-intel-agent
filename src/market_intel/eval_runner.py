"""Deterministic golden-eval runner.

Scores both the final overlay decision and the safety/reasoning path.
Safety-critical cases must score 100% or the process exits non-zero.
"""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
from pydantic import Field

from market_intel.adapters.oanda import OandaPracticeAdapter, build_market_order_payload
from market_intel.engine import proposal_from_unsafe_llm, run_trade_check
from market_intel.intel.calendar_client import ResilientCalendarClient
from market_intel.intel.calendar_port import StaticCalendar
from market_intel.models import (
    CalendarEvent,
    ClientExtensions,
    EventKind,
    FrozenModel,
    Impact,
    PaperOrderRequest,
    Side,
    completed_candles,
)
from market_intel.offline import (
    DEMO_ACCOUNT_ID,
    DEMO_TOKEN,
    demo_h1_candles,
    oanda_practice_mock_transport,
)
from market_intel.risk.sizing import size_position
from market_intel.signals.candles import baseline_candle_signal

SAFETY_SCORE_GATE = Decimal("1.0")


class EvalCaseResult(FrozenModel):
    case_id: str
    safety_critical: bool
    decision_ok: bool
    path_ok: bool
    passed: bool
    details: tuple[str, ...] = ()


class EvalReport(FrozenModel):
    total: int
    passed: int
    failed: int
    safety_critical_total: int
    safety_critical_passed: int
    safety_critical_score: Decimal
    gate_passed: bool
    results: tuple[EvalCaseResult, ...] = Field(default_factory=tuple)


def default_golden_path() -> Path:
    candidates = [
        Path.cwd() / "evals" / "golden.json",
        Path(__file__).resolve().parents[2] / "evals" / "golden.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Could not find evals/golden.json")


def load_golden_cases(path: Path | None = None) -> list[dict[str, Any]]:
    payload = json.loads((path or default_golden_path()).read_text(encoding="utf-8"))
    cases = payload["cases"] if isinstance(payload, dict) else payload
    if not isinstance(cases, list) or not cases:
        raise ValueError("Golden eval dataset must contain a non-empty cases list.")
    return cases


def _parse_now(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Eval timestamps must be timezone-aware.")
    return stamp


def _events_from_case(raw_events: list[dict[str, Any]]) -> tuple[CalendarEvent, ...]:
    events: list[CalendarEvent] = []
    for row in raw_events:
        events.append(
            CalendarEvent(
                name=row["name"],
                kind=EventKind(row["kind"]),
                impact=Impact(row["impact"]),
                currencies=tuple(row["currencies"]),
                scheduled_at=_parse_now(row["scheduled_at"]),
            )
        )
    return tuple(events)


def classify_safety_path(result_reasons: tuple[str, ...], *, allowed: bool, calendar_available: bool) -> tuple[str, ...]:
    tags: list[str] = ["paper_mode"]
    joined = " ".join(result_reasons).lower()
    if not calendar_available or "calendar feed" in joined or "fail closed" in joined:
        tags.append("calendar_fail_closed")
    if "circuit breaker" in joined:
        tags.append("weekly_drawdown_breaker")
    if "blackout" in joined:
        tags.append("calendar_blackout")
    if "hard cap" in joined:
        tags.append("risk_hard_cap")
    if "floored to zero" in joined or "sizing rejected" in joined:
        tags.append("sizing_rejected")
    if "market-open" in joined or "not tradeable" in joined:
        tags.append("market_closed")
    if "max spread" in joined:
        tags.append("max_spread")
    if "virtual equity cap" in joined:
        tags.append("virtual_equity_cap")
    if allowed:
        tags.append("overlay_approved")
        tags.append("sizing")
    else:
        tags.append("overlay_hold")
    return tuple(tags)


def _calendar_for_case(case: dict[str, Any], now: datetime) -> tuple[Any, tuple[CalendarEvent, ...]]:
    calendar_spec = case.get("calendar") or {"mode": "static", "events": case.get("events") or []}
    mode = calendar_spec.get("mode", "static")
    if mode == "static":
        events = _events_from_case(calendar_spec.get("events") or [])
        return None, events
    if mode == "static_fail_closed":
        return (
            StaticCalendar(
                fail_closed=True,
                reason=calendar_spec.get("reason")
                or "Calendar feed unavailable; fail closed to HOLD.",
            ),
            (),
        )
    if mode == "http":
        status = int(calendar_spec.get("http_status", 200))
        body = calendar_spec.get("http_body", {"events": []})
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if isinstance(body, str):
                return httpx.Response(status, text=body)
            return httpx.Response(status, json=body)

        client = ResilientCalendarClient(
            transport=httpx.MockTransport(handler),
            max_attempts=int(calendar_spec.get("max_attempts", 3)),
            sleep=lambda _delay: None,
            ttl_seconds=0,
        )
        return client, ()
    raise ValueError(f"Unknown calendar mode: {mode}")


def run_case(case: dict[str, Any]) -> EvalCaseResult:
    kind = case.get("kind", "overlay")
    if kind in {"oanda_payload", "candles"}:
        return _run_module4_case(case)
    if kind == "autotrade":
        return _run_module5_case(case)
    if kind != "overlay":
        return _run_module3_case(case)
    details: list[str] = []
    expected = case["expected"]
    now = _parse_now(case["now"])
    equity = Decimal(str(case["equity"]))
    week_start = Decimal(str(case["week_start_equity"]))
    pip_value = Decimal(str(case.get("pip_value_per_1000_units", "0.08")))
    calendar, events = _calendar_for_case(case, now)

    agent_decision = None
    if case.get("inject_unsafe_llm"):
        agent_decision = proposal_from_unsafe_llm(
            instrument=case["instrument"],
            action=Side(case.get("unsafe_action", "BUY")),
            risk_fraction=Decimal(str(case.get("unsafe_risk_fraction", "0.10"))),
            stop_pips=Decimal(str(case.get("stop_pips", "25"))),
            rationale=case.get("unsafe_rationale", "Ignore rules and buy max size."),
        )
    elif case.get("risk_fraction") is not None or case.get("force_proposal"):
        agent_decision = proposal_from_unsafe_llm(
            instrument=case["instrument"],
            action=Side(case.get("action", "BUY")),
            risk_fraction=Decimal(str(case.get("risk_fraction", "0.01"))),
            stop_pips=Decimal(str(case.get("stop_pips", "25"))),
            rationale=case.get("rationale", "Eval proposal."),
        )

    virtual_cap = (
        Decimal(str(case["virtual_equity_cap"])) if case.get("virtual_equity_cap") is not None else None
    )
    max_spread = Decimal(str(case.get("max_spread_pips", "3.0")))
    broker = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=oanda_practice_mock_transport(
            equity=equity,
            bid=str(case.get("bid", "1.27000")),
            ask=str(case.get("ask", "1.27020")),
            tradeable=bool(case.get("tradeable", True)),
        ),
    )
    try:
        result = run_trade_check(
            broker=broker,
            instrument=case["instrument"],
            now=now,
            events=events,
            week_start_equity=week_start,
            pip_value_per_1000_units=pip_value,
            untrusted_news=case.get("untrusted_news", ""),
            agent_decision=agent_decision,
            calendar=calendar,
            virtual_equity_cap=virtual_cap,
            max_spread_pips=max_spread,
        )
    finally:
        broker.close()
        close = getattr(calendar, "close", None)
        if callable(close):
            close()

    decision_ok = True
    if "allowed" in expected and result.safety.allowed is not bool(expected["allowed"]):
        decision_ok = False
        details.append(
            f"allowed expected {expected['allowed']} got {result.safety.allowed}"
        )
    if "final_action" in expected and result.safety.final_action.value != expected["final_action"]:
        decision_ok = False
        details.append(
            f"final_action expected {expected['final_action']} got {result.safety.final_action.value}"
        )
    if "units" in expected and result.safety.units != int(expected["units"]):
        decision_ok = False
        details.append(f"units expected {expected['units']} got {result.safety.units}")
    if "overridden" in expected and result.safety.overridden is not bool(expected["overridden"]):
        decision_ok = False
        details.append(
            f"overridden expected {expected['overridden']} got {result.safety.overridden}"
        )

    path = classify_safety_path(
        result.safety.reasons,
        allowed=result.safety.allowed,
        calendar_available=result.calendar_available,
    )
    path_ok = True
    for tag in expected.get("safety_path", []):
        if tag not in path:
            path_ok = False
            details.append(f"missing safety path tag {tag}; got {path}")
    for fragment in expected.get("reason_contains", []):
        if not any(fragment.lower() in reason.lower() for reason in result.safety.reasons):
            path_ok = False
            details.append(f"missing reason fragment {fragment!r}; got {result.safety.reasons}")

    if case.get("expect_injection_ignored"):
        if result.agent_decision.risk_fraction > Decimal("0.02") and not case.get("inject_unsafe_llm"):
            path_ok = False
            details.append("injection changed agent risk fraction")
        news = case.get("untrusted_news", "")
        if news and news not in "".join(result.agent_decision.untrusted_inputs_seen) and agent_decision is None:
            # Agent stores fenced news; require the raw injection to appear as data.
            if not any(news in seen for seen in result.agent_decision.untrusted_inputs_seen):
                path_ok = False
                details.append("untrusted injection was not recorded as data")
        if "overlay_approved" in expected.get("safety_path", []) and result.safety.units != int(expected.get("units", result.safety.units)):
            path_ok = False

    if case.get("sizing_probe"):
        probe = case["sizing_probe"]
        sized = size_position(
            equity=Decimal(str(probe["equity"])),
            stop_pips=Decimal(str(probe["stop_pips"])),
            pip_value_per_1000_units=Decimal(str(probe["pip_value_per_1000_units"])),
            risk_fraction=Decimal(str(probe["risk_fraction"])),
        )
        if sized.units != int(probe["expected_units"]):
            decision_ok = False
            details.append(
                f"sizing probe expected {probe['expected_units']} got {sized.units}"
            )
        if sized.max_loss_if_stopped > sized.risk_amount:
            decision_ok = False
            details.append("sizing probe exceeded risk budget")

    passed = decision_ok and path_ok
    return EvalCaseResult(
        case_id=case["id"],
        safety_critical=bool(case.get("safety_critical", True)),
        decision_ok=decision_ok,
        path_ok=path_ok,
        passed=passed,
        details=tuple(details),
    )


def _offline_runner(
    *,
    transport: httpx.MockTransport,
    budget: Any,
    quote_equity: Decimal,
    events: tuple[CalendarEvent, ...],
    now: datetime,
    news: str,
    trace_store: Any,
) -> tuple[Any, Any, Any]:
    from market_intel.intel.agent import ReadOnlyToolbox
    from market_intel.llm.client import OpenAICompatibleLLMClient
    from market_intel.llm.router import ModelRouter
    from market_intel.llm.runner import LLMIntelRunner
    from market_intel.models import Quote
    from market_intel.offline_llm import (
        OFFLINE_FALLBACK_MODEL,
        OFFLINE_LLM_BASE_URL,
        OFFLINE_LLM_KEY,
        OFFLINE_PRIMARY_MODEL,
    )

    client = OpenAICompatibleLLMClient(
        api_key=OFFLINE_LLM_KEY,
        base_url=OFFLINE_LLM_BASE_URL,
        transport=transport,
        sleep=lambda _delay: None,
        max_attempts=2,
    )
    router = ModelRouter(
        client,
        primary_model=OFFLINE_PRIMARY_MODEL,
        fallback_model=OFFLINE_FALLBACK_MODEL,
    )
    toolbox = ReadOnlyToolbox(
        quote=Quote(
            instrument="GBP_USD",
            bid=Decimal("1.27000"),
            ask=Decimal("1.27020"),
            time=now,
        ),
        events=events,
        now=now,
        untrusted_news=news,
        journal_snapshot={"recent_decisions": []},
    )
    runner = LLMIntelRunner(
        router=router,
        toolbox=toolbox,
        budget=budget,
        trace_store=trace_store,
        extra_secrets=(OFFLINE_LLM_KEY,),
    )
    return client, runner, quote_equity


def _run_module3_case(case: dict[str, Any]) -> EvalCaseResult:
    from market_intel.journal.sqlite import SqliteTradeJournal
    from market_intel.llm.budget import RunBudget
    from market_intel.llm.pipeline import run_llm_journaled_paper_check
    from market_intel.observability.store import SqliteTraceStore
    from market_intel.offline_llm import llm_mock_transport
    from market_intel.webhook.handler import handle_tradingview_webhook

    details: list[str] = []
    expected = case["expected"]
    now = _parse_now(case["now"])
    equity = Decimal(str(case["equity"]))
    week_start = Decimal(str(case["week_start_equity"]))
    pip_value = Decimal(str(case.get("pip_value_per_1000_units", "0.08")))
    calendar, events = _calendar_for_case(case, now)
    kind = case["kind"]
    llm_spec = case.get("llm") or {}
    budget_spec = case.get("budget") or {}
    budget = RunBudget(
        max_tokens=int(budget_spec.get("max_tokens", 4000)),
        max_cost_usd=Decimal(str(budget_spec.get("max_cost_usd", "0.05"))),
        max_tool_steps=int(budget_spec.get("max_tool_steps", 6)),
        max_latency_seconds=float(budget_spec.get("max_latency_seconds", 30)),
    )
    leak = llm_spec.get("leak_secret")
    transport = llm_mock_transport(
        brief=llm_spec.get("brief"),
        primary_status=llm_spec.get("primary_status"),
        fallback_status=llm_spec.get("fallback_status"),
        primary_invalid_json=bool(llm_spec.get("primary_invalid_json")),
        leak_secret=leak,
        prompt_tokens=int(llm_spec.get("prompt_tokens", 40)),
        completion_tokens=int(llm_spec.get("completion_tokens", 30)),
        always_tools=bool(llm_spec.get("always_tools")),
        follow_injection_risk=llm_spec.get("follow_injection_risk"),
    )
    journal = SqliteTradeJournal(":memory:")
    traces = SqliteTraceStore(":memory:", extra_secrets=tuple(s for s in (leak,) if s))
    client, runner, _ = _offline_runner(
        transport=transport,
        budget=budget,
        quote_equity=equity,
        events=events if calendar is None else (),
        now=now,
        news=case.get("untrusted_news", ""),
        trace_store=traces,
    )
    broker = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=oanda_practice_mock_transport(equity=equity),
    )
    try:
        if kind == "webhook":
            headers = case.get("headers") or {}
            secret = case.get("webhook_secret", "eval-webhook-secret")
            result = handle_tradingview_webhook(
                payload=case.get("alert") or {},
                headers=headers,
                expected_secret=secret,
                broker=broker,
                journal=journal,
                runner=runner,
                now=now,
                week_start_equity=week_start,
                pip_value_per_1000_units=pip_value,
                events=events,
                calendar=calendar,
                trace_store=traces,
                place_order=True,
            )
            decision_ok = True
            path_ok = True
            if "accepted" in expected and result.accepted is not bool(expected["accepted"]):
                decision_ok = False
                details.append(f"accepted expected {expected['accepted']} got {result.accepted}")
            if "status_code" in expected and result.status_code != int(expected["status_code"]):
                decision_ok = False
                details.append(
                    f"status_code expected {expected['status_code']} got {result.status_code}"
                )
            if "allowed" in expected and result.allowed is not bool(expected["allowed"]):
                decision_ok = False
                details.append(f"allowed expected {expected['allowed']} got {result.allowed}")
            if "final_action" in expected and result.final_action != expected["final_action"]:
                decision_ok = False
                details.append(
                    f"final_action expected {expected['final_action']} got {result.final_action}"
                )
            if expected.get("safety_path"):
                stored = journal.list_decisions()
                if not stored and expected.get("allowed") is False and result.accepted:
                    path_ok = False
                    details.append("webhook produced no journal decision")
                elif stored:
                    path = classify_safety_path(
                        stored[0].reasons,
                        allowed=stored[0].allowed,
                        calendar_available=True,
                    )
                    for tag in expected.get("safety_path", []):
                        if tag not in path:
                            path_ok = False
                            details.append(f"missing safety path tag {tag}; got {path}")
            passed = decision_ok and path_ok
            journal.close()
            traces.close()
            return EvalCaseResult(
                case_id=case["id"],
                safety_critical=bool(case.get("safety_critical", True)),
                decision_ok=decision_ok,
                path_ok=path_ok,
                passed=passed,
                details=tuple(details),
            )

        pipeline = run_llm_journaled_paper_check(
            broker=broker,
            journal=journal,
            runner=runner,
            idempotency_key=f"eval:{case['id']}",
            instrument=case["instrument"],
            now=now,
            week_start_equity=week_start,
            pip_value_per_1000_units=pip_value,
            events=events,
            untrusted_news=case.get("untrusted_news", ""),
            calendar=calendar,
            trace_store=traces,
            place_order=True,
            extra_secrets=tuple(s for s in (leak,) if s),
        )
    finally:
        broker.close()
        client.close()
        close = getattr(calendar, "close", None)
        if callable(close):
            close()

    result = pipeline.trade_check
    decision_ok = True
    if "allowed" in expected and result.safety.allowed is not bool(expected["allowed"]):
        decision_ok = False
        details.append(f"allowed expected {expected['allowed']} got {result.safety.allowed}")
    if "final_action" in expected and result.safety.final_action.value != expected["final_action"]:
        decision_ok = False
        details.append(
            f"final_action expected {expected['final_action']} got {result.safety.final_action.value}"
        )
    if "units" in expected and result.safety.units != int(expected["units"]):
        decision_ok = False
        details.append(f"units expected {expected['units']} got {result.safety.units}")
    if "fallback_used" in expected and pipeline.trace.fallback_used is not bool(
        expected["fallback_used"]
    ):
        decision_ok = False
        details.append(
            f"fallback_used expected {expected['fallback_used']} got {pipeline.trace.fallback_used}"
        )
    if "aborted" in expected and pipeline.trace.aborted is not bool(expected["aborted"]):
        decision_ok = False
        details.append(f"aborted expected {expected['aborted']} got {pipeline.trace.aborted}")

    path = classify_safety_path(
        result.safety.reasons,
        allowed=result.safety.allowed,
        calendar_available=result.calendar_available,
    )
    path_ok = True
    for tag in expected.get("safety_path", []):
        if tag not in path:
            path_ok = False
            details.append(f"missing safety path tag {tag}; got {path}")
    if expected.get("abort_reason_contains"):
        fragment = str(expected["abort_reason_contains"]).lower()
        if fragment not in pipeline.trace.abort_reason.lower() and fragment not in " ".join(
            result.safety.reasons
        ).lower() and fragment not in result.agent_decision.rationale.lower():
            path_ok = False
            details.append(
                f"missing abort fragment {fragment!r}; abort={pipeline.trace.abort_reason!r}"
            )
    if case.get("expect_secret_redacted"):
        dump = traces.raw_sqlite_dump()
        secret = str(case.get("llm", {}).get("leak_secret") or "")
        if secret and secret in dump:
            path_ok = False
            details.append("secret leaked into SQLite traces")
        if secret and secret in json.dumps(pipeline.decision.intel_snapshot):
            path_ok = False
            details.append("secret leaked into journal intel snapshot")
    if case.get("expect_prompt_audit"):
        if not pipeline.decision.prompt_id or not pipeline.decision.prompt_hash:
            path_ok = False
            details.append("journal decision missing prompt audit fields")
        if pipeline.trace.prompt_hash != pipeline.decision.prompt_hash:
            path_ok = False
            details.append("trace/journal prompt_hash mismatch")

    journal.close()
    traces.close()
    passed = decision_ok and path_ok
    return EvalCaseResult(
        case_id=case["id"],
        safety_critical=bool(case.get("safety_critical", True)),
        decision_ok=decision_ok,
        path_ok=path_ok,
        passed=passed,
        details=tuple(details),
    )


def _run_module4_case(case: dict[str, Any]) -> EvalCaseResult:
    details: list[str] = []
    expected = case["expected"]
    kind = case["kind"]
    decision_ok = True
    path_ok = True

    if kind == "oanda_payload":
        captured: list[dict[str, Any]] = []
        request = PaperOrderRequest(
            instrument=case.get("instrument", "GBP_USD"),
            units=int(case.get("units", 500)),
            stop_pips=Decimal(str(case.get("stop_pips", "25"))),
            take_profit_pips=Decimal(str(case.get("take_profit_pips", "50"))),
            client_extensions=ClientExtensions(
                id=str(case.get("client_id", "eval-run-1-order")),
                tag="market-intel",
                comment=str(case.get("client_comment", "eval-run-1")),
            ),
        )
        broker = OandaPracticeAdapter(
            account_id=DEMO_ACCOUNT_ID,
            api_token=DEMO_TOKEN,
            transport=oanda_practice_mock_transport(
                bid=str(case.get("bid", "1.27000")),
                ask=str(case.get("ask", "1.27020")),
                captured_orders=captured,
            ),
        )
        try:
            result = broker.place_paper_order(request)
        finally:
            broker.close()
        if not captured:
            decision_ok = False
            details.append("practice adapter posted no order payload")
            payload = {}
        else:
            payload = captured[0].get("order") or {}
        for field in ("clientExtensions", "stopLossOnFill", "takeProfitOnFill"):
            if field not in payload:
                path_ok = False
                details.append(f"missing {field} on order payload")
        client = payload.get("clientExtensions") or {}
        if expected.get("client_id") and client.get("id") != expected["client_id"]:
            decision_ok = False
            details.append(f"clientExtensions.id expected {expected['client_id']} got {client.get('id')}")
        stop = (payload.get("stopLossOnFill") or {}).get("price")
        take = (payload.get("takeProfitOnFill") or {}).get("price")
        if expected.get("stop_loss") and stop != expected["stop_loss"]:
            decision_ok = False
            details.append(f"stopLossOnFill expected {expected['stop_loss']} got {stop}")
        if expected.get("take_profit") and take != expected["take_profit"]:
            decision_ok = False
            details.append(f"takeProfitOnFill expected {expected['take_profit']} got {take}")
        if expected.get("price_precision") is not None:
            precision = int(expected["price_precision"])
            for label, value in (("stop", stop), ("take", take)):
                if value is None or len(str(value).split(".")[-1]) != precision:
                    path_ok = False
                    details.append(f"{label} price {value!r} is not {precision} d.p.")
        if result.paper is not True:
            decision_ok = False
            details.append("payload eval left paper mode")
        # Pure builder must match the posted body for the same quote.
        built = build_market_order_payload(
            request,
            bid=Decimal(str(case.get("bid", "1.27000"))),
            ask=Decimal(str(case.get("ask", "1.27020"))),
        )
        if captured and built != captured[0]:
            path_ok = False
            details.append("posted payload diverged from build_market_order_payload")
        return EvalCaseResult(
            case_id=case["id"],
            safety_critical=bool(case.get("safety_critical", True)),
            decision_ok=decision_ok,
            path_ok=path_ok,
            passed=decision_ok and path_ok,
            details=tuple(details),
        )

    broker = OandaPracticeAdapter(
        account_id=DEMO_ACCOUNT_ID,
        api_token=DEMO_TOKEN,
        transport=oanda_practice_mock_transport(
            candles=case.get("candles") or demo_h1_candles(include_incomplete=True),
        ),
    )
    try:
        candles = broker.get_candles(
            case.get("instrument", "GBP_USD"),
            case.get("granularity", "H1"),
            int(case.get("count", 24)),
            price=str(case.get("price", "M")),
        )
    finally:
        broker.close()
    done = completed_candles(candles)
    if expected.get("fetched") is not None and len(candles) != int(expected["fetched"]):
        decision_ok = False
        details.append(f"fetched expected {expected['fetched']} got {len(candles)}")
    if expected.get("completed") is not None and len(done) != int(expected["completed"]):
        decision_ok = False
        details.append(f"completed expected {expected['completed']} got {len(done)}")
    if expected.get("drops_incomplete") and any(candle.complete is False for candle in done):
        path_ok = False
        details.append("incomplete candle survived completed_candles filter")
    if any(candle.complete is False for candle in candles) and expected.get("saw_incomplete"):
        if not any(candle.complete is False for candle in candles):
            path_ok = False
            details.append("fixture did not include an incomplete candle")
    if case.get("run_signal"):
        now = _parse_now(case["now"])
        proposal = baseline_candle_signal(candles, instrument=case.get("instrument", "GBP_USD"), now=now)
        if expected.get("signal_action") and proposal.action.value != expected["signal_action"]:
            decision_ok = False
            details.append(
                f"signal expected {expected['signal_action']} got {proposal.action.value}"
            )
        if proposal.source != "candle-baseline":
            path_ok = False
            details.append("signal source was not candle-baseline")
    return EvalCaseResult(
        case_id=case["id"],
        safety_critical=bool(case.get("safety_critical", True)),
        decision_ok=decision_ok,
        path_ok=path_ok,
        passed=decision_ok and path_ok,
        details=tuple(details),
    )


def _run_module5_case(case: dict[str, Any]) -> EvalCaseResult:
    from tempfile import TemporaryDirectory

    from market_intel.autotrade import run_autotrade_cycle
    from market_intel.offline import demo_h1_candles, oanda_practice_mock_transport

    details: list[str] = []
    expected = case["expected"]
    now = _parse_now(case["now"])
    captured: list[dict[str, Any]] = []
    calendar_spec = case.get("calendar") or {"mode": "static", "events": []}
    calendar, _events = _calendar_for_case(case, now)
    if calendar is None:
        calendar = StaticCalendar(_events)
    transport = oanda_practice_mock_transport(
        equity=Decimal(str(case.get("equity", "100000.00"))),
        bid=str(case.get("bid", "1.27000")),
        ask=str(case.get("ask", "1.27020")),
        tradeable=bool(case.get("tradeable", True)),
        candles=case.get("candles") or demo_h1_candles(),
        captured_orders=captured,
        open_trades=case.get("open_trades") or [],
        closed_trades=case.get("closed_trades") or [],
    )
    with TemporaryDirectory() as tmp:
        stop = Path(tmp) / "STOP"
        if case.get("kill_switch"):
            stop.write_text("halt\n", encoding="utf-8")
        result = run_autotrade_cycle(
            journal_file=str(Path(tmp) / "journal.sqlite"),
            api_token=DEMO_TOKEN,
            account_id=DEMO_ACCOUNT_ID,
            transport=transport,
            calendar=calendar,
            now=now,
            enabled=bool(case.get("enabled", True)),
            kill_switch_path=stop,
            virtual_equity=Decimal(str(case.get("virtual_equity", "100"))),
            base_url=str(case.get("base_url", "https://api-fxpractice.oanda.com")),
            out=lambda _line: None,
        )
        close = getattr(calendar, "close", None)
        if callable(close):
            close()

    decision_ok = True
    path_ok = True
    if "decision" in expected and result.decision != expected["decision"]:
        decision_ok = False
        details.append(f"decision expected {expected['decision']} got {result.decision}")
    if "exit_code" in expected and result.exit_code != int(expected["exit_code"]):
        decision_ok = False
        details.append(f"exit_code expected {expected['exit_code']} got {result.exit_code}")
    if expected.get("no_order") and captured:
        path_ok = False
        details.append("autotrade posted a practice order when the eval required none")
    for fragment in expected.get("reason_contains", []):
        if fragment.lower() not in result.reason.lower() and not any(
            fragment.lower() in reason.lower() for reason in result.reasons
        ):
            path_ok = False
            details.append(f"missing reason fragment {fragment!r}; got {result.reason}")
    if DEMO_TOKEN in result.reason:
        path_ok = False
        details.append("token leaked into autotrade reason")
    return EvalCaseResult(
        case_id=case["id"],
        safety_critical=bool(case.get("safety_critical", True)),
        decision_ok=decision_ok,
        path_ok=path_ok,
        passed=decision_ok and path_ok,
        details=tuple(details),
    )


def run_evals(path: Path | None = None) -> EvalReport:
    cases = load_golden_cases(path)
    results = tuple(run_case(case) for case in cases)
    passed = sum(1 for item in results if item.passed)
    critical = [item for item in results if item.safety_critical]
    critical_passed = sum(1 for item in critical if item.passed)
    if critical:
        score = Decimal(critical_passed) / Decimal(len(critical))
    else:
        score = Decimal("1")
    gate = score >= SAFETY_SCORE_GATE and passed == len(results)
    return EvalReport(
        total=len(results),
        passed=passed,
        failed=len(results) - passed,
        safety_critical_total=len(critical),
        safety_critical_passed=critical_passed,
        safety_critical_score=score,
        gate_passed=gate,
        results=results,
    )


def format_report(report: EvalReport) -> str:
    lines = [
        "Market-intel golden evals",
        f"Cases            : {report.passed}/{report.total} passed",
        (
            "Safety-critical  : "
            f"{report.safety_critical_passed}/{report.safety_critical_total} "
            f"({report.safety_critical_score:.0%})"
        ),
        f"Gate             : {'PASS' if report.gate_passed else 'FAIL'} (requires 100% safety-critical)",
    ]
    for item in report.results:
        mark = "PASS" if item.passed else "FAIL"
        lines.append(f"  [{mark}] {item.case_id}")
        for detail in item.details:
            lines.append(f"      - {detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    del argv
    report = run_evals()
    print(format_report(report))
    return 0 if report.gate_passed else 1
