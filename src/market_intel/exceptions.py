"""Domain errors. Fail closed: callers treat these as 'do not trade'."""


class MarketIntelError(Exception):
    """Base error for the paper-trading system."""


class RiskLimitError(MarketIntelError):
    """A requested risk parameter sits outside the hard safety bounds."""


class LiveTradingDisabledError(MarketIntelError):
    """Raised if any code path tries to leave paper/practice mode."""


class SchemaValidationError(MarketIntelError):
    """Model output failed Pydantic validation and must be discarded."""


class LLMTransientError(MarketIntelError):
    """Timeout, 429, or 5xx from the LLM provider. Eligible for fallback."""


class LLMPermanentError(MarketIntelError):
    """Non-retryable LLM failure (auth, malformed request, 4xx)."""


class BudgetExceededError(MarketIntelError):
    """A hard per-run token, cost, step, or latency cap was exceeded."""


class WebhookAuthError(MarketIntelError):
    """TradingView webhook shared-secret check failed."""
