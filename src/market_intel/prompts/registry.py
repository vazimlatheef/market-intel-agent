"""Named, versioned prompt registry with deterministic SHA-256 hashes."""

from __future__ import annotations

import hashlib
from typing import Iterable

from pydantic import Field

from market_intel.models import FrozenModel
from market_intel.prompts import market_intel as market_intel_prompt


class PromptRecord(FrozenModel):
    """One immutable prompt revision. Hash covers id, version, and body."""

    prompt_id: str
    version: str
    system_prompt: str
    user_template: str
    tool_instructions: str
    content_hash: str = Field(min_length=64, max_length=64)

    def render_user(self, **kwargs: str) -> str:
        return self.user_template.format(**kwargs)


def hash_prompt_content(
    *,
    prompt_id: str,
    version: str,
    system_prompt: str,
    user_template: str,
    tool_instructions: str,
) -> str:
    canonical = "\n".join(
        [
            prompt_id.strip(),
            version.strip(),
            system_prompt.replace("\r\n", "\n").strip(),
            user_template.replace("\r\n", "\n").strip(),
            tool_instructions.replace("\r\n", "\n").strip(),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _record(
    *,
    prompt_id: str,
    version: str,
    system_prompt: str,
    user_template: str,
    tool_instructions: str,
) -> PromptRecord:
    digest = hash_prompt_content(
        prompt_id=prompt_id,
        version=version,
        system_prompt=system_prompt,
        user_template=user_template,
        tool_instructions=tool_instructions,
    )
    return PromptRecord(
        prompt_id=prompt_id,
        version=version,
        system_prompt=system_prompt,
        user_template=user_template,
        tool_instructions=tool_instructions,
        content_hash=digest,
    )


_REGISTRY: dict[tuple[str, str], PromptRecord] = {
    (market_intel_prompt.PROMPT_ID, market_intel_prompt.PROMPT_VERSION): _record(
        prompt_id=market_intel_prompt.PROMPT_ID,
        version=market_intel_prompt.PROMPT_VERSION,
        system_prompt=market_intel_prompt.SYSTEM_PROMPT,
        user_template=market_intel_prompt.USER_TEMPLATE,
        tool_instructions=market_intel_prompt.TOOL_INSTRUCTIONS,
    )
}

DEFAULT_PROMPT_ID = market_intel_prompt.PROMPT_ID
DEFAULT_PROMPT_VERSION = market_intel_prompt.PROMPT_VERSION


def get_prompt(
    prompt_id: str = DEFAULT_PROMPT_ID,
    version: str = DEFAULT_PROMPT_VERSION,
) -> PromptRecord:
    try:
        return _REGISTRY[(prompt_id, version)]
    except KeyError as exc:
        raise KeyError(f"Unknown prompt {prompt_id!r} version {version!r}.") from exc


def list_prompts() -> tuple[PromptRecord, ...]:
    return tuple(_REGISTRY[key] for key in sorted(_REGISTRY))


def register_prompt(record: PromptRecord) -> None:
    """Test helper: register an extra revision. Production prompts stay in code."""

    expected = hash_prompt_content(
        prompt_id=record.prompt_id,
        version=record.version,
        system_prompt=record.system_prompt,
        user_template=record.user_template,
        tool_instructions=record.tool_instructions,
    )
    if record.content_hash != expected:
        raise ValueError("Prompt content_hash does not match canonical SHA-256.")
    _REGISTRY[(record.prompt_id, record.version)] = record


def known_versions(prompt_id: str) -> tuple[str, ...]:
    versions: Iterable[str] = (
        version for (pid, version) in _REGISTRY if pid == prompt_id
    )
    return tuple(sorted(versions))
