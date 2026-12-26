"""Route routine steps to a small model and fall back on transient failure."""

from __future__ import annotations

from pydantic import Field

from market_intel.exceptions import LLMPermanentError, LLMTransientError, SchemaValidationError
from market_intel.llm.port import LLMClient, LLMCompletion, LLMCompletionRequest
from market_intel.models import FrozenModel

DEFAULT_PRIMARY_MODEL = "gpt-4o-mini"
DEFAULT_FALLBACK_MODEL = "gpt-4o"


class RoutedCompletion(FrozenModel):
    completion: LLMCompletion
    model: str
    fallback_used: bool
    attempts: int = Field(ge=1)
    primary_error: str = ""


class ModelRouter:
    """Try the primary model, then the fallback, on timeout/5xx/schema errors."""

    def __init__(
        self,
        client: LLMClient,
        *,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        schema_attempts_per_model: int = 2,
    ) -> None:
        if schema_attempts_per_model < 1:
            raise ValueError("schema_attempts_per_model must be at least 1.")
        self._client = client
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self._schema_attempts = schema_attempts_per_model

    def complete(
        self,
        request: LLMCompletionRequest,
        *,
        force_fallback: bool = False,
    ) -> RoutedCompletion:
        primary_error = ""
        attempts = 0
        if not force_fallback:
            try:
                completion, attempts = self._complete_model(
                    request, self.primary_model, start_attempts=attempts
                )
                return RoutedCompletion(
                    completion=completion,
                    model=self.primary_model,
                    fallback_used=False,
                    attempts=attempts,
                )
            except (LLMTransientError, SchemaValidationError) as exc:
                primary_error = str(exc)
                attempts = getattr(exc, "attempts", attempts) or attempts or 1

        if self.fallback_model == self.primary_model:
            raise LLMTransientError(primary_error or "Primary model failed.")

        completion, attempts = self._complete_model(
            request, self.fallback_model, start_attempts=attempts
        )
        return RoutedCompletion(
            completion=completion,
            model=self.fallback_model,
            fallback_used=True,
            attempts=max(attempts, 1),
            primary_error=primary_error or ("forced fallback" if force_fallback else ""),
        )

    def _complete_model(
        self,
        request: LLMCompletionRequest,
        model: str,
        *,
        start_attempts: int,
    ) -> tuple[LLMCompletion, int]:
        last_schema: SchemaValidationError | None = None
        attempts = start_attempts
        routed = request.model_copy(update={"model": model})
        for _ in range(self._schema_attempts):
            attempts += 1
            try:
                return self._client.complete(routed), attempts
            except SchemaValidationError as exc:
                last_schema = exc
                continue
            except LLMPermanentError:
                raise
        raise last_schema or SchemaValidationError("LLM schema validation exhausted.")
