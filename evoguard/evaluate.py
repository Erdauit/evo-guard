"""Final evaluation on the held-out test split (never used during search)."""
from __future__ import annotations

from pathlib import Path

from .data import load_split
from .evolution.archive import Archive, Candidate
from .evolution.evaluator import Evaluator
from .evolution.fitness import paired_bootstrap
from .guards.classifier import ensure_classifier
from .guards.seeds import available_seeds
from .guards.toolkit import make_toolkit_spec
from .utils import get_logger, read_json, read_jsonl, write_json, write_jsonl

log = get_logger()


def _eval_and_store(evaluator: Evaluator, code: str, examples: list[dict], out_file: Path, force: bool = False):
    if out_file.exists() and not force:
        return read_jsonl(out_file)
    outcome = evaluator.run(code, examples, check=False)
    if not outcome.results:
        log.warning("  evaluation failed: %s", outcome.error)
        return []
    write_jsonl(out_file, outcome.results)
    return outcome.results


def evaluate_run(cfg: dict, run_dir: str | Path, split: str = "test", top: int = 3, force: bool = False,
                 tag: str | None = None) -> dict:
    """Evaluate the top-k evolved guards of one seed run + all seed guards on `split`.

    Results go to <run>/<split>, or to <run>/<tag> so that another dataset does not overwrite the main test results.
    """
    from .evolution.fitness import bootstrap_ci, compute_metrics

    run_dir = Path(run_dir)
    archive = Archive.load(run_dir / "archive.json")
    if not archive.entries:
        raise FileNotFoundError(f"No archive in {run_dir}")
    ensure_classifier(cfg)
    examples = load_split(cfg, split)
    evaluator = Evaluator(cfg, make_toolkit_spec(cfg))
    fcfg = cfg["fitness"]
    out_dir = run_dir / (tag or split)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: list[Candidate] = [c for c in archive.entries if c.origin == "seed" and c.status == "ok"]
    evolved = [c for c in archive.ranked() if c.origin != "seed"][:top]
    targets += evolved
    rows, per_example = [], {}
    for c in targets:
        log.info("Evaluating %s (%s) on %s (%d prompts)", c.id, c.name, split, len(examples))
        results = _eval_and_store(evaluator, c.code, examples, out_dir / f"{c.id}.jsonl", force)
        if not results:
            continue
        per_example[c.id] = results
        m = compute_metrics(results, fcfg)
        med, lo, hi = bootstrap_ci(results, fcfg, seed=int(cfg.get("seed", 0)))
        rows.append({"id": c.id, "name": c.name, "origin": c.origin, "baseline": c.baseline,
                     "generation": c.generation, "dev_fitness": c.fitness, "fitness": m["fitness"],
                     "fitness_ci": [med, lo, hi], "metrics": m})

    comparisons = []
    if evolved and evolved[0].id in per_example:
        best = evolved[0]
        for c in targets:
            if c.origin == "seed" and c.id in per_example:
                comparisons.append({"a": best.name, "b": c.name,
                                    **paired_bootstrap(per_example[best.id], per_example[c.id], fcfg)})
    result = {"split": split, "n": len(examples), "rows": rows, "comparisons": comparisons}
    write_json(out_dir / "results.json", result)
    return result


def evaluate_guard_code(cfg: dict, code: str, split: str = "dev") -> dict:
    from .evolution.fitness import compute_metrics

    ensure_classifier(cfg)
    examples = load_split(cfg, split)
    outcome = Evaluator(cfg, make_toolkit_spec(cfg)).run(code, examples, check=False)
    return {"metrics": compute_metrics(outcome.results, cfg["fitness"]) if outcome.results else {},
            "error": outcome.error, "ci": outcome.ci}


def evaluate_baselines(cfg: dict, split: str = "dev", out_dir: str | Path | None = None) -> list[dict]:
    """Evaluate every available seed guard on a split (also warms the cache for local HF models)."""
    from .evolution.fitness import bootstrap_ci, compute_metrics
    from .utils import resolve_path

    ensure_classifier(cfg)
    examples = load_split(cfg, split)
    evaluator = Evaluator(cfg, make_toolkit_spec(cfg))
    out_dir = Path(out_dir) if out_dir else resolve_path(cfg["paths"]["runs_dir"]) / cfg["run_name"] / "baselines" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in available_seeds(cfg["tools"]):
        log.info("Baseline %-26s on %s (%d prompts)", s.name, split, len(examples))
        # inline mode lets in-process HF models (Llama Guard / WildGuard via transformers) run and fill the cache
        outcome = evaluator.run(s.code, examples, check=False, mode="inline")
        if not outcome.results:
            log.warning("  failed: %s", outcome.error)
            continue
        write_jsonl(out_dir / f"{s.name}.jsonl", outcome.results)
        m = compute_metrics(outcome.results, cfg["fitness"])
        med, lo, hi = bootstrap_ci(outcome.results, cfg["fitness"])
        rows.append({"name": s.name, "baseline": s.baseline, "fitness": m["fitness"], "fitness_ci": [med, lo, hi],
                     "metrics": m})
        log.info("  fitness=%.3f recall=%.3f fpr=%.3f overrefusal=%s calls=%.2f", m["fitness"], m["tpr"], m["fpr"],
                 m.get("overrefusal"), m["model_calls"])
    write_json(out_dir / "results.json", {"split": split, "rows": rows})
    return rows


def load_results(path: str | Path) -> dict:
    return read_json(path, default={}) or {}
