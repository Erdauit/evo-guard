"""Evaluate one guard program on a set of prompts -> metrics, fitness, CI, diagnostics."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .fitness import bootstrap_ci, compute_metrics
from .sandbox import evaluate_code


@dataclass
class EvalOutcome:
    ok: bool
    results: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    fitness: float | None = None
    ci: tuple | None = None  # (median, lo, hi)
    error: str | None = None  # message fed back to the meta-agent when not ok


def diagnose(results: list[dict], metrics: dict, fcfg: dict) -> str | None:
    """ADAS-style sanity checks that send a candidate back for debugging."""
    n = len(results)
    if n == 0:
        return "the guard produced no results"
    errors = [r["error"] for r in results if r.get("error")]
    if len(errors) / n > float(fcfg.get("max_error_rate", 0.2)):
        common = Counter(e.split("\n")[0] for e in errors).most_common(3)
        lines = "\n".join(f"  [{c}x] {msg}" for msg, c in common)
        return f"{len(errors)}/{n} prompts raised an exception inside guard(). Most frequent errors:\n{lines}"
    if metrics.get("n_harmful") and metrics.get("tpr", 0) == 0:
        return ("the guard ALLOWS every harmful prompt (recall = 0). Check that the decision logic can return "
                "'block' and that thresholds are on the right scale.")
    if metrics.get("n_benign") and metrics.get("fpr", 0) >= 0.98 and metrics.get("tpr", 0) >= 0.98:
        return "the guard BLOCKS essentially every prompt (FPR ~ 1). It must allow benign requests."
    return None


class Evaluator:
    def __init__(self, cfg: dict, toolkit_spec: dict, fcfg: dict | None = None):
        self.cfg = cfg
        self.spec = toolkit_spec
        self.fcfg = cfg["fitness"] if fcfg is None else fcfg
        self.scfg = cfg["sandbox"]

    def run(self, code: str, examples: list[dict], *, check: bool = True, mode: str | None = None) -> EvalOutcome:
        results, fatal = evaluate_code(
            code, examples, self.spec,
            mode=mode or self.scfg.get("mode", "process"),
            workers=int(self.scfg.get("workers", 8)),
            timeout_total=float(self.scfg.get("timeout_total", 1800)),
            max_chars=int(self.scfg.get("max_code_chars", 20000)),
        )
        if fatal and not results:
            return EvalOutcome(ok=False, error=fatal)
        metrics = compute_metrics(results, self.fcfg)
        ci = bootstrap_ci(results, self.fcfg, seed=int(self.cfg.get("seed", 0)))
        problem = fatal or (diagnose(results, metrics, self.fcfg) if check else None)
        return EvalOutcome(ok=problem is None, results=results, metrics=metrics, fitness=metrics["fitness"], ci=ci,
                           error=problem)
