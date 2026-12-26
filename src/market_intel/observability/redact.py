"""Redact secrets and PII before traces, logs, or SQLite persistence."""

from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"

_BEARER = re.compile(r"(?i)(bearer\s+)([A-Za-z0-9._\-+/=]{8,})")
_SK_KEY = re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,})\b")
_API_KEY_ASSIGN = re.compile(
    r"(?i)((?:api[_-]?key|secret|token|password|authorization)\s*[:=]\s*)([^\s,;\"']+)"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_OANDA_TOKENISH = re.compile(r"\b[0-9a-f]{32}-[0-9a-f]{32}\b", re.IGNORECASE)

_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "api-key",
        "authorization",
        "token",
        "access_token",
        "secret",
        "password",
        "webhook_secret",
        "oanda_api_token",
        "llm_api_key",
    }
)


def redact_text(value: str, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Strip bearer tokens, API keys, emails, and caller-supplied secrets."""

    redacted = value
    for secret in extra_secrets:
        if secret and secret in redacted:
            redacted = redacted.replace(secret, REDACTED)
    redacted = _BEARER.sub(rf"\1{REDACTED}", redacted)
    redacted = _SK_KEY.sub(REDACTED, redacted)
    redacted = _API_KEY_ASSIGN.sub(rf"\1{REDACTED}", redacted)
    redacted = _OANDA_TOKENISH.sub(REDACTED, redacted)
    redacted = _EMAIL.sub(REDACTED, redacted)
    return redacted


def redact_payload(value: Any, *, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact strings and sensitive dict keys."""

    if isinstance(value, str):
        return redact_text(value, extra_secrets=extra_secrets)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SENSITIVE_KEYS:
                cleaned[str(key)] = REDACTED
            else:
                cleaned[str(key)] = redact_payload(item, extra_secrets=extra_secrets)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact_payload(item, extra_secrets=extra_secrets) for item in value]
    return value
