"""Domain errors. Fail closed: callers treat these as 'do not trade'."""


class MarketIntelError(Exception):
    """Base error for the paper-trading system."""


class RiskLimitError(MarketIntelError):
    """A requested risk parameter sits outside the hard safety bounds."""


class LiveTradingDisabledError(MarketIntelError):
    """Raised if any code path tries to leave paper/practice mode."""


class SchemaValidationError(MarketIntelError):
    """Model output failed Pydantic validation and must be discarded."""
