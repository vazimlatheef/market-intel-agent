"""Bounded LLM tool-calling loop that emits a MarketIntelDecision.

The model may inspect read-only tools and return a MarketIntelBrief. Schema
failures, budget overruns, and fallback exhaustion fail closed to HOLD.
`enforce_safety_overlay` still runs after this runner and cannot be overridden
by model text.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, Callable, Sequence

from pydantic import Field, ValidationError, field_validator

from market_intel.exceptions import (
    BudgetExceededError,
    LLMPermanentError,
    LLMTransientError,
    SchemaValidationError,
)
from market_intel.intel.agent import (
    MarketIntelDecision,
    ReadOnlyToolbox,
    ToolCallRecord,
    fence_untrusted,
    parse_model_output_or_hold,
)
from market_intel.llm.budget import BudgetMeter, RunBudget
from market_intel.llm.port import LLMMessage
from market_intel.llm.pricing import estimate_cost_usd
from market_intel.llm.router import ModelRouter
from market_intel.llm.tools import TOOL_SPECS, execute_tool
from market_intel.models import CalendarEvent, FrozenModel, Side, normalize_instrument
from market_intel.observability.models import RunTrace, TraceSpan
from market_intel.observability.redact import redact_payload, redact_text
from market_intel.observability.store import SqliteTraceStore
from market_intel.prompts.registry import PromptRecord, get_prompt
from market_intel.risk.sizing import DEFAULT_RISK_FRACTION


class MarketIntelBrief(FrozenModel):
    """Strict LLM intel output. Extra fields such as place_order are rejected."""

    instrument: str
    action: Side
    confidence: float = Field(ge=0.0, le=1.0)
    risk_fraction: Decimal = Field(gt=0, le=1)
    stop_pips: Decimal = Field(gt=0)
    rationale: str
    key_risks: tuple[str, ...] = ()

    @field_validator("instrument")
    @classmethod
    def _instrument_ok(cls, value: str) -> str:
        return normalize_instrument(value)


def parse_brief(payload: dict[str, Any]) -> MarketIntelBrief:
    try:
        return MarketIntelBrief.model_validate(payload)
    except ValidationError as exc:
        raise SchemaValidationError(f"MarketIntelBrief failed schema validation: {exc}") from exc


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:]
        stripped = stripped.strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Model content was not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise SchemaValidationError("Model content must be a JSON object.")
    return payload


def hold_decision(instrument: str, rationale: str) -> MarketIntelDecision:
    return parse_model_output_or_hold(
        {
            "instrument": instrument,
            "action": "HOLD",
            "confidence": 0.0,
            "risk_fraction": str(DEFAULT_RISK_FRACTION),
            "stop_pips": "25",
            "rationale": rationale,
            "tool_calls": [],
            "untrusted_inputs_seen": [],
        },
        instrument=instrument,
    )


class LLMIntelRunner:
    """Paper-only LLM intel runner with routing, budgets, and tracing."""

    def __init__(
        self,
        *,
        router: ModelRouter,
        toolbox: ReadOnlyToolbox,
        budget: RunBudget | None = None,
        prompt: PromptRecord | None = None,
        trace_store: SqliteTraceStore | None = None,
        extra_secrets: tuple[str, ...] = (),
        clock: Callable[[], float] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._router = router
        self._toolbox = toolbox
        self._budget = budget or RunBudget()
        self._prompt = prompt or get_prompt()
        self._trace_store = trace_store
        self._extra_secrets = extra_secrets
        self._clock = clock or time.monotonic
        self._now_fn = now_fn

    @property
    def prompt(self) -> PromptRecord:
        return self._prompt

    def bind_toolbox(self, toolbox: ReadOnlyToolbox) -> None:
        """Attach the request-scoped read-only toolbox before `decide`."""

        self._toolbox = toolbox

    def decide(
        self,
        *,
        instrument: str,
        now: datetime,
        events: Sequence[CalendarEvent] = (),
        untrusted_news: str = "",
        alert_context: str = "",
        run_id: str | None = None,
    ) -> tuple[MarketIntelDecision, RunTrace]:
        del events  # Calendar facts are served through the read-only toolbox.
        symbol = normalize_instrument(instrument)
        run_id = run_id or str(uuid.uuid4())
        meter = BudgetMeter(self._budget)
        started = self._clock()
        tool_records: list[ToolCallRecord] = []
        spans: list[TraceSpan] = []
        fallback_used = False
        model_used = self._router.primary_model
        input_tokens = 0
        output_tokens = 0
        cost = Decimal("0")
        aborted = False
        abort_reason = ""

        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=self._prompt.system_prompt),
            LLMMessage(
                role="system",
                content=self._prompt.tool_instructions,
            ),
            LLMMessage(
                role="user",
                content=self._prompt.render_user(
                    instrument=symbol,
                    now=now.isoformat(),
                    alert_context=fence_untrusted(alert_context) if alert_context else "(none)",
                ),
            ),
        ]

        decision: MarketIntelDecision | None = None
        schema_failures = 0
        force_fallback = False
        max_rounds = self._budget.max_tool_steps + 4

        try:
            for _round in range(max_rounds):
                meter.check_latency(self._clock() - started)
                remaining_tokens = max(1, self._budget.max_tokens - meter.tokens_used)
                routed = self._router.complete(
                    request=_completion_request(
                        messages=tuple(messages),
                        max_tokens=min(512, remaining_tokens),
                        json_mode=False,
                    ),
                    force_fallback=force_fallback,
                )
                fallback_used = fallback_used or routed.fallback_used
                model_used = routed.model
                completion = routed.completion
                step_cost = estimate_cost_usd(routed.model, completion.usage)
                meter.add_completion(
                    tokens=completion.usage.total_tokens,
                    cost_usd=step_cost,
                    latency_ms=completion.latency_ms,
                )
                input_tokens += completion.usage.input_tokens
                output_tokens += completion.usage.output_tokens
                cost += step_cost
                spans.append(
                    self._span(
                        run_id=run_id,
                        name="llm.complete",
                        now=now,
                        model=routed.model,
                        fallback_used=routed.fallback_used,
                        completion_tokens=(
                            completion.usage.input_tokens,
                            completion.usage.output_tokens,
                        ),
                        cost=step_cost,
                        latency_ms=completion.latency_ms,
                        tool_calls=tuple(call.name for call in completion.tool_calls),
                        payload={
                            "finish_reason": completion.finish_reason,
                            "content": completion.content or "",
                            "primary_error": routed.primary_error,
                        },
                    )
                )

                if completion.tool_calls:
                    messages.append(
                        LLMMessage(
                            role="assistant",
                            content=completion.content or "",
                            tool_calls=completion.tool_calls,
                        )
                    )
                    for call in completion.tool_calls:
                        meter.add_tool_step()
                        result, record = execute_tool(
                            self._toolbox,
                            name=call.name,
                            arguments=call.arguments,
                            default_instrument=symbol,
                        )
                        tool_records.append(record)
                        spans.append(
                            self._span(
                                run_id=run_id,
                                name=f"tool.{call.name}",
                                now=now,
                                model=routed.model,
                                fallback_used=routed.fallback_used,
                                completion_tokens=(0, 0),
                                cost=Decimal("0"),
                                latency_ms=0,
                                tool_calls=(call.name,),
                                payload={
                                    "arguments": call.arguments,
                                    "result": result,
                                    "trusted": record.trusted,
                                },
                            )
                        )
                        messages.append(
                            LLMMessage(
                                role="tool",
                                content=result,
                                name=call.name,
                                tool_call_id=call.id,
                            )
                        )
                    continue

                if not completion.content:
                    schema_failures += 1
                    if schema_failures >= 2:
                        raise SchemaValidationError("Model returned empty content.")
                    messages.append(
                        LLMMessage(
                            role="user",
                            content="Return only the MarketIntelBrief JSON object.",
                        )
                    )
                    continue

                try:
                    brief = parse_brief(_extract_json_object(completion.content))
                except SchemaValidationError:
                    schema_failures += 1
                    if schema_failures >= 2 and not force_fallback:
                        # Primary exhausted schema retries: fall back, then HOLD.
                        force_fallback = True
                        fallback_used = True
                        schema_failures = 0
                        messages.append(
                            LLMMessage(
                                role="user",
                                content=(
                                    "Previous model output failed schema validation. "
                                    "Return only a valid MarketIntelBrief JSON object."
                                ),
                            )
                        )
                        continue
                    if schema_failures >= 2:
                        raise
                    messages.append(
                        LLMMessage(
                            role="assistant",
                            content=completion.content,
                        )
                    )
                    messages.append(
                        LLMMessage(
                            role="user",
                            content=(
                                "Your previous output failed schema validation. "
                                "Return only a valid MarketIntelBrief JSON object."
                            ),
                        )
                    )
                    continue

                seen = []
                if untrusted_news:
                    seen.append(fence_untrusted(untrusted_news))
                if alert_context:
                    seen.append(fence_untrusted(alert_context))
                decision = MarketIntelDecision(
                    instrument=brief.instrument,
                    action=brief.action,
                    confidence=brief.confidence,
                    risk_fraction=brief.risk_fraction,
                    stop_pips=brief.stop_pips,
                    rationale=brief.rationale,
                    tool_calls=tuple(tool_records),
                    untrusted_inputs_seen=tuple(seen),
                )
                break
            if decision is None:
                raise SchemaValidationError("Tool-calling loop ended without a brief.")
        except BudgetExceededError as exc:
            aborted = True
            abort_reason = str(exc)
            decision = hold_decision(symbol, abort_reason)
        except (SchemaValidationError, LLMTransientError, LLMPermanentError) as exc:
            aborted = True
            abort_reason = f"{exc} Fail closed to HOLD."
            decision = hold_decision(symbol, abort_reason)

        latency_ms = max(meter.latency_ms, int((self._clock() - started) * 1000))
        trace = RunTrace(
            run_id=run_id,
            prompt_id=self._prompt.prompt_id,
            prompt_version=self._prompt.version,
            prompt_hash=self._prompt.content_hash,
            model=model_used,
            fallback_used=fallback_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
            tool_calls=tuple(record.tool_name for record in tool_records),
            safety_decision="",
            aborted=aborted,
            abort_reason=redact_text(abort_reason, extra_secrets=self._extra_secrets),
            spans=tuple(spans),
            created_at=now,
        )
        return decision, trace

    def attach_safety(self, trace: RunTrace, safety_decision: str) -> RunTrace:
        updated = trace.model_copy(
            update={
                "safety_decision": safety_decision,
                "spans": tuple(
                    span.model_copy(update={"safety_decision": safety_decision})
                    if span.name == "overlay"
                    else span
                    for span in trace.spans
                ),
            }
        )
        return updated

    def _span(
        self,
        *,
        run_id: str,
        name: str,
        now: datetime,
        model: str,
        fallback_used: bool,
        completion_tokens: tuple[int, int],
        cost: Decimal,
        latency_ms: int,
        tool_calls: tuple[str, ...],
        payload: dict[str, Any],
    ) -> TraceSpan:
        return TraceSpan(
            span_id=str(uuid.uuid4()),
            run_id=run_id,
            name=name,
            prompt_id=self._prompt.prompt_id,
            prompt_version=self._prompt.version,
            prompt_hash=self._prompt.content_hash,
            model=model,
            fallback_used=fallback_used,
            input_tokens=completion_tokens[0],
            output_tokens=completion_tokens[1],
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
            tool_calls=tool_calls,
            payload=redact_payload(payload, extra_secrets=self._extra_secrets),
            started_at=now,
        )


def _completion_request(
    *,
    messages: tuple[LLMMessage, ...],
    max_tokens: int,
    json_mode: bool,
):
    from market_intel.llm.port import LLMCompletionRequest

    return LLMCompletionRequest(
        model="placeholder",
        messages=messages,
        tools=TOOL_SPECS,
        max_tokens=max_tokens,
        temperature=0.0,
        json_mode=json_mode,
    )
