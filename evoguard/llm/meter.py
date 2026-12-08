"""Accounting of tool calls, tokens, cost and latency.

`Meter` is attached to the thread that evaluates one prompt (via a ContextVar), so every
tool / model call made by a guard program on that prompt is charged to that prompt.
`GLOBAL_USAGE` aggregates totals per role (meta-agent, analyst, guard models).
"""
from __future__ import annotations

import contextlib
import contextvars
import threading
from collections import Counter
from dataclasses import dataclass, field

from ..utils import truncate

MAX_TRACE = 60


@dataclass
class Meter:
    calls: Counter = field(default_factory=Counter)
    model_calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency: float = 0.0  # simulated sequential latency: original (uncached) model latency + local compute
    trace: list = field(default_factory=list)

    def add_model(self, role: str, result) -> None:
        self.model_calls += 1
        self.cached_calls += int(bool(result.cached))
        self.prompt_tokens += int(result.prompt_tokens or 0)
        self.completion_tokens += int(result.completion_tokens or 0)
        self.cost_usd += float(result.cost_usd or 0.0)
        self.latency += float(result.latency or 0.0)

    def add_tool(self, name: str, seconds: float = 0.0) -> None:
        self.calls[name] += 1
        self.latency += seconds

    def log(self, message: str) -> None:
        if len(self.trace) < MAX_TRACE:
            self.trace.append(truncate(message, 400))

    def to_dict(self) -> dict:
        return {
            "calls": dict(self.calls),
            "model_calls": self.model_calls,
            "cached_calls": self.cached_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "latency": round(self.latency, 4),
            "trace": list(self.trace),
        }


_CURRENT: contextvars.ContextVar[Meter | None] = contextvars.ContextVar("evoguard_meter", default=None)


def current_meter() -> Meter | None:
    return _CURRENT.get()


@contextlib.contextmanager
def use_meter(meter: Meter):
    token = _CURRENT.set(meter)
    try:
        yield meter
    finally:
        _CURRENT.reset(token)


class UsageTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.by_role: dict[str, dict] = {}

    def add(self, role: str, result) -> None:
        with self._lock:
            d = self.by_role.setdefault(
                role, {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
            )
            d["calls"] += 1
            d["cached"] += int(bool(result.cached))
            d["prompt_tokens"] += int(result.prompt_tokens or 0)
            d["completion_tokens"] += int(result.completion_tokens or 0)
            if not result.cached:
                d["cost_usd"] += float(result.cost_usd or 0.0)

    def snapshot(self) -> dict:
        with self._lock:
            return {k: dict(v) for k, v in self.by_role.items()}


GLOBAL_USAGE = UsageTracker()
