"""LLM client port. The intel runner depends on this, not on a vendor SDK."""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field

from market_intel.models import FrozenModel


class LLMMessage(FrozenModel):
    """One chat message. Tool results stay untrusted data."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple["LLMToolCall", ...] = ()


class LLMToolSpec(FrozenModel):
    """JSON-schema description of a read-only tool the model may call."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class LLMToolCall(FrozenModel):
    """A model-requested tool invocation. Execution is allowlisted."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMUsage(FrozenModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMCompletionRequest(FrozenModel):
    model: str
    messages: tuple[LLMMessage, ...]
    tools: tuple[LLMToolSpec, ...] = ()
    max_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    json_mode: bool = False


class LLMCompletion(FrozenModel):
    model: str
    content: str | None = None
    tool_calls: tuple[LLMToolCall, ...] = ()
    usage: LLMUsage
    finish_reason: str = "stop"
    latency_ms: int = Field(ge=0)
    raw_id: str = ""


@runtime_checkable
class LLMClient(Protocol):
    """Chat-completions port. Implementations must be timeout-bounded."""

    def complete(self, request: LLMCompletionRequest) -> LLMCompletion:
        """Return one completion or raise a typed LLM error."""

    def close(self) -> None:
        """Release HTTP resources."""
