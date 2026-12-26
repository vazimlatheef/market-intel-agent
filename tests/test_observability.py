"""Prompt hashes, trace persistence, budget fields, and secret redaction."""

from datetime import datetime, timezone
from decimal import Decimal

from market_intel.intel.agent import ReadOnlyToolbox
from market_intel.llm.client import OpenAICompatibleLLMClient
from market_intel.llm.router import ModelRouter
from market_intel.llm.runner import LLMIntelRunner
from market_intel.models import Quote
from market_intel.observability.redact import redact_payload, redact_text
from market_intel.observability.store import SqliteTraceStore
from market_intel.offline_llm import (
    OFFLINE_FALLBACK_MODEL,
    OFFLINE_LLM_BASE_URL,
    OFFLINE_LLM_KEY,
    OFFLINE_PRIMARY_MODEL,
    llm_mock_transport,
)
from market_intel.prompts.registry import get_prompt, hash_prompt_content

NOW = datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc)
SECRET = "sk-live-THISMUSTNOTLEAK123456"


def test_prompt_hash_is_deterministic_sha256() -> None:
    prompt = get_prompt()
    again = hash_prompt_content(
        prompt_id=prompt.prompt_id,
        version=prompt.version,
        system_prompt=prompt.system_prompt,
        user_template=prompt.user_template,
        tool_instructions=prompt.tool_instructions,
    )
    assert prompt.version == "v1.0.0"
    assert prompt.content_hash == again
    assert len(prompt.content_hash) == 64


def test_redact_text_strips_bearer_keys_and_emails() -> None:
    raw = (
        "Authorization: Bearer abcdefghijklmnop "
        "key sk-ABCDEFGHijkl "
        "contact trader@example.com"
    )
    cleaned = redact_text(raw)
    assert "abcdefghijklmnop" not in cleaned
    assert "sk-ABCDEFGHijkl" not in cleaned
    assert "trader@example.com" not in cleaned
    assert "[REDACTED]" in cleaned


def test_redact_payload_hides_sensitive_keys() -> None:
    cleaned = redact_payload({"api_key": "secret-value", "note": "ok"})
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["note"] == "ok"


def test_saved_traces_never_contain_leaked_secrets() -> None:
    store = SqliteTraceStore(":memory:", extra_secrets=(SECRET, OFFLINE_LLM_KEY))
    client = OpenAICompatibleLLMClient(
        api_key=OFFLINE_LLM_KEY,
        base_url=OFFLINE_LLM_BASE_URL,
        transport=llm_mock_transport(leak_secret=SECRET),
        sleep=lambda _delay: None,
    )
    runner = LLMIntelRunner(
        router=ModelRouter(
            client,
            primary_model=OFFLINE_PRIMARY_MODEL,
            fallback_model=OFFLINE_FALLBACK_MODEL,
        ),
        toolbox=ReadOnlyToolbox(
            quote=Quote(
                instrument="GBP_USD",
                bid=Decimal("1.27000"),
                ask=Decimal("1.27020"),
                time=NOW,
            ),
            events=(),
            now=NOW,
            untrusted_news="",
        ),
        extra_secrets=(SECRET, OFFLINE_LLM_KEY),
    )
    try:
        _decision, trace = runner.decide(instrument="GBP/USD", now=NOW, run_id="trace-1")
        stored = store.record_run(trace.model_copy(update={"safety_decision": "ALLOWED:BUY:500"}))
        dump = store.raw_sqlite_dump()
        exported = store.export_json()
    finally:
        client.close()
        store.close()

    assert stored.prompt_hash
    assert stored.spans
    assert SECRET not in dump
    assert OFFLINE_LLM_KEY not in dump
    assert SECRET not in str(exported)
    assert "Bearer" not in dump or "[REDACTED]" in dump
