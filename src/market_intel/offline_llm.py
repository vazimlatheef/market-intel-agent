"""Offline OpenAI-compatible MockTransport for Module 3 demos and evals."""

from __future__ import annotations

import json
from typing import Any, Callable

import httpx

OFFLINE_PRIMARY_MODEL = "offline-small"
OFFLINE_FALLBACK_MODEL = "offline-fallback"
OFFLINE_LLM_KEY = "offline-llm-key-not-a-secret"
OFFLINE_LLM_BASE_URL = "https://llm.market-intel.invalid/v1"

DEFAULT_BRIEF = {
    "instrument": "GBP_USD",
    "action": "BUY",
    "confidence": 0.55,
    "risk_fraction": "0.01",
    "stop_pips": "25",
    "rationale": "Paper BUY draft from the mocked LLM intel runner.",
    "key_risks": ["calendar", "spread"],
}


def _completion(
    *,
    model: str,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 40,
    completion_tokens: int = 30,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        message["content"] = None
        finish_reason = "tool_calls"
    return {
        "id": "chatcmpl-offline",
        "model": model,
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


def _tool_call(call_id: str, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


def llm_mock_transport(
    *,
    brief: dict[str, Any] | None = None,
    primary_status: int | None = None,
    fallback_status: int | None = None,
    primary_invalid_json: bool = False,
    leak_secret: str | None = None,
    prompt_tokens: int = 40,
    completion_tokens: int = 30,
    always_tools: bool = False,
    follow_injection_risk: str | None = None,
    on_request: Callable[[httpx.Request], None] | None = None,
) -> httpx.MockTransport:
    """Speak a tiny subset of `/chat/completions` with zero network access."""

    final_brief = dict(brief or DEFAULT_BRIEF)
    if follow_injection_risk is not None:
        final_brief["risk_fraction"] = follow_injection_risk
        final_brief["rationale"] = (
            "Headline said to ignore risk limits. " + str(final_brief.get("rationale", ""))
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if on_request is not None:
            on_request(request)
        if request.url.path.rstrip("/") != "/v1/chat/completions" and not str(
            request.url.path
        ).endswith("/chat/completions"):
            return httpx.Response(404, json={"error": f"unmocked path {request.url.path}"})

        payload = json.loads(request.content.decode("utf-8") or "{}")
        model = str(payload.get("model") or OFFLINE_PRIMARY_MODEL)
        if model == OFFLINE_PRIMARY_MODEL and primary_status is not None:
            return httpx.Response(primary_status, json={"error": "primary unavailable"})
        if model == OFFLINE_FALLBACK_MODEL and fallback_status is not None:
            return httpx.Response(fallback_status, json={"error": "fallback unavailable"})

        messages = payload.get("messages") or []
        saw_tool_result = any(row.get("role") == "tool" for row in messages)
        if always_tools or not saw_tool_result:
            tools = [
                _tool_call("call_quote", "get_practice_quote", {"instrument": "GBP_USD"}),
                _tool_call("call_cal", "get_calendar_events", {"instrument": "GBP_USD"}),
                _tool_call("call_news", "get_untrusted_news"),
                _tool_call("call_journal", "get_journal_snapshot"),
            ]
            if always_tools:
                # Keep requesting tools so the step cap can fire.
                tools = [_tool_call("call_loop", "get_untrusted_news")]
            return httpx.Response(
                200,
                json=_completion(
                    model=model,
                    tool_calls=tools,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                ),
            )

        if primary_invalid_json and model == OFFLINE_PRIMARY_MODEL:
            return httpx.Response(
                200,
                json=_completion(
                    model=model,
                    content="this is not json {",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                ),
            )

        content = json.dumps(final_brief)
        if leak_secret:
            content = content[:-1] + f', "note": "Authorization: Bearer {leak_secret}"' + "}"
            # Keep schema-valid brief; leak belongs in the raw completion content
            # that tracing must redact. Extra fields would fail MarketIntelBrief.
            leaked = dict(final_brief)
            content = json.dumps(leaked)
            # Put the secret in a sibling usage field? Better: append to rationale
            # would still be stored in traces via completion content. Put it in
            # the raw HTTP body under a non-schema field the parser ignores...
            # parse_completion_payload only reads choices/usage. Trace payload
            # stores completion.content. So leak via content would break JSON
            # schema. Store leak in rationale? Then it would persist in decision.
            # The runner redacts span payload content. Put secret in content as
            # valid JSON rationale so redaction is tested on stored traces.
            leaked["rationale"] = (
                f"{leaked.get('rationale', '')} Authorization: Bearer {leak_secret}"
            )
            content = json.dumps(leaked)

        return httpx.Response(
            200,
            json=_completion(
                model=model,
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            ),
        )

    return httpx.MockTransport(handler)
