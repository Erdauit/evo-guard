"""The archive of discovered guard programs (ADAS archive, AgenticRed selection)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..utils import read_json, write_json


@dataclass
class Candidate:
    id: str
    generation: int
    name: str
    thought: str
    code: str
    origin: str = "meta"  # seed | meta
    baseline: bool = False
    status: str = "pending"  # ok | failed
    error: str | None = None
    fitness: float | None = None  # full-dev fitness (archive members)
    fitness_ci: list | None = None  # [median, lo, hi]
    screen_fitness: float | None = None  # fitness on the screening subset
    metrics: dict = field(default_factory=dict)
    screen_metrics: dict = field(default_factory=dict)
    debug_attempts: int = 0
    selected: bool = False
    created: float = field(default_factory=time.time)
    meta_usage: dict = field(default_factory=dict)

    def short(self) -> str:
        f = "n/a" if self.fitness is None else f"{self.fitness:.3f}"
        m = self.metrics or {}
        return (f"{self.id} [{self.name}] fitness={f} recall={m.get('tpr')} fpr={m.get('fpr')} "
                f"overrefusal={m.get('overrefusal')} calls={m.get('model_calls')}")

    @staticmethod
    def from_dict(d: dict) -> "Candidate":
        known = set(Candidate.__dataclass_fields__)
        return Candidate(**{k: v for k, v in d.items() if k in known})


class Archive:
    def __init__(self, entries: list[Candidate] | None = None):
        self.entries: list[Candidate] = list(entries or [])

    def add(self, cand: Candidate) -> None:
        self.entries.append(cand)

    def ids(self) -> set[str]:
        return {c.id for c in self.entries}

    def get(self, cid: str) -> Candidate | None:
        return next((c for c in self.entries if c.id == cid), None)

    def scored(self) -> list[Candidate]:
        return [c for c in self.entries if c.status == "ok" and c.fitness is not None]

    def best(self, origin: str | None = None) -> Candidate | None:
        pool = [c for c in self.scored() if origin is None or c.origin == origin]
        return max(pool, key=lambda c: c.fitness) if pool else None

    def ranked(self) -> list[Candidate]:
        return sorted(self.scored(), key=lambda c: c.fitness, reverse=True)

    def for_prompt(self, k: int) -> list[Candidate]:
        """Seeds + the top-k discoveries, in creation order (the meta-agent sees the progression)."""
        seeds = [c for c in self.scored() if c.origin == "seed"]
        found = sorted([c for c in self.scored() if c.origin != "seed"], key=lambda c: c.fitness, reverse=True)[:k]
        keep = {c.id for c in seeds + found}
        return [c for c in self.entries if c.id in keep]

    def save(self, path: str | Path) -> None:
        write_json(path, [asdict(c) for c in self.entries])

    @staticmethod
    def load(path: str | Path) -> "Archive":
        return Archive([Candidate.from_dict(d) for d in (read_json(path, default=[]) or [])])
