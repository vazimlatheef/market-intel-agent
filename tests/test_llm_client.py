"""OpenAI-compatible LLM client: timeouts, retries, MockTransport, live-host reject."""

import json

import httpx
import pytest

from market_intel.exceptions import LiveTradingDisabledError, LLMTransientError, SchemaValidationError
from market_intel.llm.client import OpenAICompatibleLLMClient
from market_intel.llm.port import LLMCompletionRequest, LLMMessage
from market_intel.offline_llm import OFFLINE_LLM_BASE_URL, OFFLINE_LLM_KEY, llm_mock_transport


def _request() -> LLMCompletionRequest:
    return LLMCompletionRequest(
        model="offline-small",
        messages=(LLMMessage(role="user", content="hello"),),
        max_tokens=64,
    )


def test_client_parses_mock_completion() -> None:
    client = OpenAICompatibleLLMClient(
        api_key=OFFLINE_LLM_KEY,
        base_url=OFFLINE_LLM_BASE_URL,
        transport=llm_mock_transport(),
        sleep=lambda _delay: None,
    )
    try:
        completion = client.complete(_request())
    finally:
        client.close()
    assert completion.tool_calls
    assert completion.usage.input_tokens == 40
    assert completion.model == "offline-small"


def test_client_retries_transient_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": "busy"})
        return llm_mock_transport().handle_request(request)

    client = OpenAICompatibleLLMClient(
        api_key=OFFLINE_LLM_KEY,
        base_url=OFFLINE_LLM_BASE_URL,
        transport=httpx.MockTransport(handler),
        sleep=lambda _delay: None,
        max_attempts=3,
    )
    try:
        completion = client.complete(_request())
    finally:
        client.close()
    assert calls["n"] == 3
    assert completion.tool_calls


def test_client_raises_after_retry_exhaustion() -> None:
    client = OpenAICompatibleLLMClient(
        api_key=OFFLINE_LLM_KEY,
        base_url=OFFLINE_LLM_BASE_URL,
        transport=httpx.MockTransport(lambda _request: httpx.Response(503, json={"error": "down"})),
        sleep=lambda _delay: None,
        max_attempts=2,
    )
    try:
        with pytest.raises(LLMTransientError):
            client.complete(_request())
    finally:
        client.close()


def test_client_rejects_live_broker_host() -> None:
    with pytest.raises(LiveTradingDisabledError):
        OpenAICompatibleLLMClient(
            api_key=OFFLINE_LLM_KEY,
            base_url="https://api-fxtrade.oanda.com/v1",
        )


def test_client_rejects_non_json_completion() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, text="not-json")

    client = OpenAICompatibleLLMClient(
        api_key=OFFLINE_LLM_KEY,
        base_url=OFFLINE_LLM_BASE_URL,
        transport=httpx.MockTransport(handler),
        sleep=lambda _delay: None,
    )
    try:
        with pytest.raises(SchemaValidationError):
            client.complete(_request())
    finally:
        client.close()


def test_client_sends_bearer_but_tests_never_need_network() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return llm_mock_transport().handle_request(request)

    client = OpenAICompatibleLLMClient(
        api_key="offline-llm-key-not-a-secret",
        base_url=OFFLINE_LLM_BASE_URL,
        transport=httpx.MockTransport(handler),
        sleep=lambda _delay: None,
    )
    try:
        client.complete(_request())
    finally:
        client.close()
    assert seen["auth"] == "Bearer offline-llm-key-not-a-secret"
    assert seen["body"]["model"] == "offline-small"
