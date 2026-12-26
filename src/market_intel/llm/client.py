"""OpenAI-compatible chat-completions adapter built on httpx.

Harness properties match the calendar client:
- strict connect/read timeouts
- bounded retries on 429, 5xx, and timeouts
- Pydantic validation of the completion envelope
- live broker hosts rejected
- tests inject httpx.MockTransport; the suite never makes a live API call
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

import httpx
from pydantic import ValidationError

from market_intel.exceptions import (
    LiveTradingDisabledError,
    LLMPermanentError,
    LLMTransientError,
    SchemaValidationError,
)
from market_intel.llm.port import (
    LLMCompletion,
    LLMCompletionRequest,
    LLMMessage,
    LLMToolCall,
    LLMUsage,
)

DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
LIVE_HOST_MARKERS = (
    "api-fxtrade.oanda.com",
    "fxtrade.oanda.com",
    "api.alpaca.markets",
)
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_CONNECT_TIMEOUT = 2.0
DEFAULT_READ_TIMEOUT = 15.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE = 0.05
DEFAULT_BACKOFF_CAP = 1.0


def _reject_live_url(url: str) -> None:
    lowered = url.lower()
    if any(marker in lowered for marker in LIVE_HOST_MARKERS):
        raise LiveTradingDisabledError(
            "LLM client refuses live broker hosts. Paper/practice mode only."
        )


def _messages_payload(messages: tuple[LLMMessage, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for message in messages:
        row: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.name:
            row["name"] = message.name
        if message.tool_call_id:
            row["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            row["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
        rows.append(row)
    return rows


def parse_completion_payload(
    payload: dict[str, Any],
    *,
    requested_model: str,
    latency_ms: int,
) -> LLMCompletion:
    """Validate an OpenAI-style chat completion into the port schema."""

    try:
        choices = payload["choices"]
        if not isinstance(choices, list) or not choices:
            raise SchemaValidationError("LLM response contained no choices.")
        message = choices[0].get("message") or {}
        usage_raw = payload.get("usage") or {}
        tool_calls: list[LLMToolCall] = []
        for raw in message.get("tool_calls") or []:
            function = raw.get("function") or {}
            arguments = function.get("arguments") or "{}"
            if isinstance(arguments, str):
                try:
                    parsed_args = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError as exc:
                    raise SchemaValidationError(
                        f"Tool arguments were not JSON: {exc}"
                    ) from exc
            elif isinstance(arguments, dict):
                parsed_args = arguments
            else:
                raise SchemaValidationError("Tool arguments must be a JSON object.")
            if not isinstance(parsed_args, dict):
                raise SchemaValidationError("Tool arguments must be a JSON object.")
            tool_calls.append(
                LLMToolCall(
                    id=str(raw.get("id") or f"call_{len(tool_calls)+1}"),
                    name=str(function.get("name") or ""),
                    arguments=parsed_args,
                )
            )
        usage = LLMUsage(
            input_tokens=int(usage_raw.get("prompt_tokens") or usage_raw.get("input_tokens") or 0),
            output_tokens=int(
                usage_raw.get("completion_tokens") or usage_raw.get("output_tokens") or 0
            ),
        )
        content = message.get("content")
        if content is not None:
            content = str(content)
        return LLMCompletion(
            model=str(payload.get("model") or requested_model),
            content=content,
            tool_calls=tuple(tool_calls),
            usage=usage,
            finish_reason=str(choices[0].get("finish_reason") or "stop"),
            latency_ms=latency_ms,
            raw_id=str(payload.get("id") or ""),
        )
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise SchemaValidationError(f"LLM completion failed schema validation: {exc}") from exc


class OpenAICompatibleLLMClient:
    """httpx LLMClient for any OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_LLM_BASE_URL,
        transport: httpx.BaseTransport | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_cap: float = DEFAULT_BACKOFF_CAP,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        _reject_live_url(base_url)
        if not api_key:
            raise ValueError("api_key is required.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap
        self._sleep = sleep or time.sleep
        self._clock = clock or time.monotonic
        timeout = httpx.Timeout(
            connect=connect_timeout,
            read=read_timeout,
            write=read_timeout,
            pool=connect_timeout,
        )
        self._timeout = timeout
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            transport=transport,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

    @property
    def timeout(self) -> httpx.Timeout:
        return self._timeout

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAICompatibleLLMClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def complete(self, request: LLMCompletionRequest) -> LLMCompletion:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": _messages_payload(request.messages),
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters
                        or {"type": "object", "properties": {}},
                    },
                }
                for tool in request.tools
            ]
        if request.json_mode:
            body["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            started = self._clock()
            try:
                response = self._client.post("/chat/completions", json=body)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.TransportError) as exc:
                last_error = LLMTransientError(
                    f"LLM network error: {exc.__class__.__name__}."
                )
                if attempt < self._max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise last_error from exc

            _reject_live_url(str(response.request.url))
            latency_ms = max(0, int((self._clock() - started) * 1000))

            if response.status_code in TRANSIENT_STATUS_CODES:
                last_error = LLMTransientError(
                    f"LLM transient HTTP {response.status_code}."
                )
                if attempt < self._max_attempts:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise last_error

            if response.status_code >= 400:
                raise LLMPermanentError(f"LLM HTTP {response.status_code}.")

            try:
                payload = response.json()
            except ValueError as exc:
                raise SchemaValidationError("LLM response was not JSON.") from exc
            if not isinstance(payload, dict):
                raise SchemaValidationError("LLM response was not a JSON object.")
            return parse_completion_payload(
                payload, requested_model=request.model, latency_ms=latency_ms
            )

        raise last_error or LLMTransientError("LLM request failed.")

    def _backoff_seconds(self, attempt: int) -> float:
        raw = min(self._backoff_cap, self._backoff_base * (2 ** (attempt - 1)))
        return raw
