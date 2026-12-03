"""The one place that talks to the Claude API.

Everything else depends on the small `LLMClient` protocol, so tests run on a scripted
fake and never spend money. Every call is logged with model, tokens, cost and latency
(CLAUDE.md "Conventions"), and responses can be cached on disk so re-running a phase
is free and deterministic.
"""

import hashlib
import json
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("deductions.llm")

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens: (input, output, cache read, cache write).
PRICES: dict[str, tuple[Decimal, Decimal, Decimal, Decimal]] = {
    "claude-opus-5-5": (Decimal(4), Decimal(20), Decimal("0.20"), Decimal(5)),
    "claude-sonnet-5-5": (Decimal(2), Decimal(10), Decimal("0.10"), Decimal("2.50")),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50"), Decimal("0.01"), Decimal("0.125")),
}

# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
FALLBACK_MODELS = frozenset({"claude-opus-5-5", "claude-sonnet-5-5"})
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(Exception):
    """The API returned something we cannot use (a refusal, an empty reply)."""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )


def cost_usd(model: str, usage: Usage) -> Decimal:
    """Dollar cost of one call, to a millionth of a dollar. Unknown models price as Opus."""
    price_in, price_out, price_read, price_write = PRICES.get(model, PRICES[DEFAULT_MODEL])
    total = (
        usage.input_tokens * price_in
        + usage.output_tokens * price_out
        + usage.cache_read_tokens * price_read
        + usage.cache_write_tokens * price_write
    ) / 1_000_000
    return total.quantize(Decimal("0.000001"))


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    usage: Usage
    latency_ms: int
    stop_reason: str | None = None

    @property
    def cost_usd(self) -> Decimal:
        return cost_usd(self.model, self.usage)


Message = dict[str, str]  # {"role": "user" | "assistant", "content": "..."}


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        max_tokens: int,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResult: ...


class AnthropicLLM:
    """`LLMClient` backed by the Anthropic SDK.

    Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login`
    profile). The system prompt is marked for caching; for models that support it,
    a refusal is retried on a fallback model server-side.
    """

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low") -> None:
        import anthropic  # imported here so tests and data generation never need a key

        self.model = model
        self.effort = effort
        self._client = anthropic.Anthropic(max_retries=4)

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        max_tokens: int,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        from anthropic import omit
        from anthropic.types.beta import (
            BetaAssistantMessageParam,
            BetaMessageParam,
            BetaOutputConfigParam,
            BetaUserMessageParam,
        )

        output_config: BetaOutputConfigParam = {"effort": self.effort}  # type: ignore[typeddict-item]
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        fallback = self.model in FALLBACK_MODELS
        api_messages: list[BetaMessageParam] = []
        for m in messages:
            if m["role"] == "user":
                api_messages.append(BetaUserMessageParam(role="user", content=m["content"]))
            else:
                api_messages.append(
                    BetaAssistantMessageParam(role="assistant", content=m["content"])
                )
        started = time.perf_counter()
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=api_messages,
            output_config=output_config,
            betas=[FALLBACK_BETA] if fallback else omit,
            fallbacks="default" if fallback else omit,
        )
        latency_ms = round((time.perf_counter() - started) * 1000)
        u = response.usage
        usage = Usage(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
        )
        if response.stop_reason == "refusal":
            raise LLMError(f"model refused (request {response._request_id})")
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResult(text, response.model, usage, latency_ms, response.stop_reason)


class Budget:
    """A spending cap shared by worker threads. Workers check it before each document
    and charge it as soon as they finish, so the cap holds however fast they run."""

    def __init__(self, cap: Decimal | None) -> None:
        self.cap = cap
        self.spent = Decimal(0)
        self._lock = threading.Lock()

    def exhausted(self) -> bool:
        with self._lock:
            return self.cap is not None and self.spent >= self.cap

    def charge(self, amount: Decimal) -> None:
        with self._lock:
            self.spent += amount


class CallLog:
    """Append-only JSONL log of every LLM call, safe to share across threads."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.calls = 0
        self.cost = Decimal(0)

    def record(
        self, purpose: str, ref: object, attempt: int, result: LLMResult, error: str | None
    ) -> None:
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "purpose": purpose,
            "ref": ref,
            "attempt": attempt,
            "model": result.model,
            **asdict(result.usage),
            "cost_usd": str(result.cost_usd),
            "latency_ms": result.latency_ms,
            "stop_reason": result.stop_reason,
            "error": error,
        }
        log.info(
            "%s ref=%s attempt=%d model=%s in=%d out=%d cost=$%s %dms%s",
            purpose,
            ref,
            attempt,
            result.model,
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.cost_usd,
            result.latency_ms,
            f" error={error}" if error else "",
        )
        with self._lock:
            self.calls += 1
            self.cost += result.cost_usd
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")


def cache_key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class ResponseCache:
    """JSONL file of {"key": ..., ...} records; later records win. Thread safe."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self._records[record["key"]] = record

    def get(self, key: str) -> dict[str, Any] | None:
        return self._records.get(key)

    def __contains__(self, key: str) -> bool:
        return key in self._records

    def __len__(self) -> int:
        return len(self._records)

    def put(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._records[record["key"]] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
