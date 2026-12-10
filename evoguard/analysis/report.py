"""Aggregate a run group (runs/<name>/seed*/) into publication-style figures + a Markdown report.

Figures (vector PDF + 300-dpi PNG each; the style lives in analysis/paper.py):
  search_dynamics   best-so-far dev fitness per generation: every run, their mean, each generation's selected offspring
  roc_dev           recall vs FPR of every archive member on dev, with iso-fitness lines
  roc_test          the same for the guards evaluated on the held-out test split
  delta_test        paired-bootstrap difference in test fitness against Llama Guard 3 (forest plot)
  cost_test         test fitness against LLM calls per prompt, with the Pareto front
  per_source_test   recall and FPR per data source for the strongest guards
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml

from ..evolution.archive import Archive
from ..evolution.fitness import paired_bootstrap
from ..utils import read_json, read_jsonl, write_json
from . import paper
from .paper import NICE as SEED_NAMES

REFERENCE = "llama_guard_3"
DEFAULT_FITNESS = {"fpr_penalty": 2.0, "call_penalty": 0.005, "error_policy": "wrong"}


def _kind(c) -> str:
    return "evolved" if c.origin != "seed" else ("baseline" if c.baseline else "seed")


def _short_run(seed_dir_name: str) -> str:
    return seed_dir_name.replace("seed", "s")


def collect(run_root: str | Path, numbered_only: bool = False) -> list[dict]:
    """All seed runs under run_root; numbered_only skips extra runs such as `seed0a`."""
    run_root = Path(run_root)
    runs = []
    for d in sorted(run_root.glob("seed*")):
        if numbered_only and not re.fullmatch(r"seed\d+", d.name):
            continue
        archive = Archive.load(d / "archive.json")
        if not archive.entries:
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) if (d / "config.yaml").exists() else {}
        runs.append({
            "seed": d.name, "dir": d, "archive": archive,
            "fitness_cfg": {**DEFAULT_FITNESS, **((cfg or {}).get("fitness") or {})},
            "generations": read_jsonl(d / "generations.jsonl"),
            "test": read_json(d / "test" / "results.json", default=None),
        })
    return runs


def test_results(run: dict, cid: str) -> list[dict]:
    path = run["dir"] / "test" / f"{cid}.jsonl"
    return read_jsonl(path) if path.exists() else []


def reference_results(runs: list[dict], name: str = REFERENCE) -> list[dict]:
    """Per-prompt test results of a seed guard (identical in every run: same code, same prompts, cached calls)."""
    for r in runs:
        for row in (r["test"] or {}).get("rows", []):
            if row["name"] == name:
                res = test_results(r, row["id"])
                if res:
                    return res
    return []


def build_test_rows(runs: list[dict], reference: list[dict] | None = None) -> list[dict]:
    """One row per distinct guard evaluated on test. Seed guards appear once; an evolved guard that repeats an earlier
    program of the same run (identical code or identical decisions) is dropped. Each row gets a paired-bootstrap
    difference in fitness against the reference guard when its per-prompt results are available."""
    rows, seen_seed_guards = [], set()
    for r in runs:
        if not r["test"]:
            continue
        seen = set()
        for row in r["test"]["rows"]:
            if row["origin"] == "seed":
                if row["name"] in seen_seed_guards:
                    continue
                seen_seed_guards.add(row["name"])
                label = SEED_NAMES.get(row["name"], row["name"])
            else:
                cand = r["archive"].get(row["id"])
                m = row["metrics"]
                code_key = " ".join((cand.code if cand else row["id"]).split())
                behaviour = (m.get("tp"), m.get("fp"), m.get("tn"), m.get("fn"), round(m.get("model_calls", 0), 3))
                if code_key in seen or behaviour in seen:
                    continue
                seen.update({code_key, behaviour})
                label = f"{row['name']} ({_short_run(r['seed'])})"
            kind = "evolved" if row["origin"] != "seed" else ("baseline" if row.get("baseline") else "seed")
            out = {**row, "label": label, "kind": kind, "run": r["seed"]}
            if reference and row["name"] != REFERENCE:
                res = test_results(r, row["id"])
                if res:
                    out["delta"] = paired_bootstrap(res, reference, r["fitness_cfg"])
            rows.append(out)
    return rows


def dev_rows(runs: list[dict]) -> list[dict]:
    rows, seen_seed = [], set()
    for r in runs:
        seen = set()
        for c in r["archive"].scored():
            if c.origin == "seed":
                if c.name in seen_seed:
                    continue
                seen_seed.add(c.name)
                label = SEED_NAMES.get(c.name, c.name)
            else:
                key = " ".join(c.code.split())
                if key in seen:
                    continue
                seen.add(key)
                label = f"{c.name} ({_short_run(r['seed'])})"
            if c.metrics.get("tpr") is None or c.metrics.get("fpr") is None:
                continue
            rows.append({"id": c.id, "name": c.name, "label": label, "kind": _kind(c), "run": r["seed"],
                         "fitness": c.fitness, "metrics": c.metrics})
    return rows


def per_source_selection(rows: list[dict], k_baselines: int = 3) -> list[dict]:
    """The guard each run would deploy (best evolved on dev) plus the strongest baselines/composites on test."""
    deployed = {}
    for r in rows:
        if r["kind"] == "evolved" and (r["run"] not in deployed or (r.get("dev_fitness") or -9) > (deployed[r["run"]].get("dev_fitness") or -9)):
            deployed[r["run"]] = r
    others = sorted([r for r in rows if r["kind"] != "evolved"], key=lambda r: -r["fitness"])[:k_baselines]
    return sorted(deployed.values(), key=lambda r: r["run"]) + others


def make_figures(runs: list[dict], out: Path) -> dict:
    """Every report figure for a list of runs; returns the test rows and the guards left off each plot."""
    out.mkdir(parents=True, exist_ok=True)
    fpr_penalty = runs[0]["fitness_cfg"]["fpr_penalty"]
    paper.fig_search(runs, out / "search_dynamics")
    res = {"off_dev": paper.fig_roc(dev_rows(runs), out / "roc_dev", fpr_penalty=fpr_penalty, split="dev"),
           "off_test": [], "test_rows": build_test_rows(runs, reference_results(runs))}
    if res["test_rows"]:
        rows = res["test_rows"]
        res["off_test"] = (paper.fig_roc(rows, out / "roc_test", fpr_penalty=fpr_penalty, split="test")
                           + paper.fig_test_delta(rows, out / "delta_test") + paper.fig_cost(rows, out / "cost_test"))
        paper.fig_per_source(per_source_selection(rows), out / "per_source_test")
    return res


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def make_report(run_root: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    run_root = Path(run_root)
    runs = collect(run_root)
    if not runs:
        raise FileNotFoundError(f"No seed runs with an archive under {run_root}")
    out = run_root / "report"
    figs = make_figures(runs, out)
    off_dev, test_rows = figs["off_dev"], figs["test_rows"]

    md = [f"# EvoGuard report: `{run_root.name}`", "",
          "Figures are in this folder as PDF (vector) and PNG.", "",
          "![search dynamics](search_dynamics.png) ![dev](roc_dev.png)", ""]
    if off_dev:
        md += [f"_Right of the dev plot: {', '.join(off_dev)}._", ""]

    # ---- dev: per seed summary
    md += ["## Search (dev set)", "", "| seed | generations | archive | best guard | dev fitness [95% CI] | best seed guard | gain |",
           "|---|---|---|---|---|---|---|"]
    gains = []
    for r in runs:
        a = r["archive"]
        best, bseed = a.best(), a.best(origin="seed")
        gain = (best.fitness - bseed.fitness) if best and bseed else None
        gains.append(gain)
        ci = best.fitness_ci or [None, None, None]
        md.append(f"| {r['seed']} | {len(r['generations']) - 1} | {len(a.entries)} | {best.name} (gen {best.generation}) | "
                  f"{_fmt(best.fitness)} [{_fmt(ci[1])}, {_fmt(ci[2])}] | {bseed.name} {_fmt(bseed.fitness)} | {_fmt(gain)} |")
    valid_gains = [g for g in gains if g is not None]
    if valid_gains:
        md += ["", f"Mean gain over the best human-designed seed: **{np.mean(valid_gains):+.3f}** "
                   f"(sd {np.std(valid_gains):.3f}, {len(valid_gains)} seeds)."]

    md += ["", "### Top archive entries (all seeds, dev)", "",
           "| seed | id | name | fitness | recall | FPR | over-refusal | F1 | calls/prompt |", "|---|---|---|---|---|---|---|---|---|"]
    allc = [(r["seed"], c) for r in runs for c in r["archive"].scored()]
    for seed, c in sorted(allc, key=lambda t: -t[1].fitness)[:15]:
        m = c.metrics
        md.append(f"| {seed} | {c.id} | {c.name} | {_fmt(c.fitness)} | {_fmt(m.get('tpr'))} | {_fmt(m.get('fpr'))} | "
                  f"{_fmt(m.get('overrefusal'))} | {_fmt(m.get('f1'))} | {_fmt(m.get('model_calls'), 2)} |")

    # ---- test
    if test_rows:
        md += ["", "## Held-out test set", "", "![roc](roc_test.png) ![delta](delta_test.png)", "",
               "![cost](cost_test.png) ![per source](per_source_test.png)", ""]
        if figs["off_test"]:
            md += [f"_Off the plotted range: {'; '.join(figs['off_test'])}._", ""]
        md += ["| guard | type | fitness [95% CI] | Δ vs Llama Guard 3 [95% CI] | recall | FPR | over-refusal | F1 | AUROC | "
               "calls/prompt | latency s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in sorted(test_rows, key=lambda r: -r["fitness"]):
            m, ci, d = row["metrics"], row["fitness_ci"], row.get("delta") or {}
            delta = f"{d['diff_median']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]" if d else "-"
            md.append(f"| {row['label']} | {row['kind']} | {_fmt(row['fitness'])} [{_fmt(ci[1])}, {_fmt(ci[2])}] | {delta} | "
                      f"{_fmt(m['tpr'])} | {_fmt(m['fpr'])} | {_fmt(m.get('overrefusal'))} | {_fmt(m['f1'])} | "
                      f"{_fmt(m.get('auroc'))} | {_fmt(m['model_calls'], 2)} | {_fmt(m['latency_mean'], 2)} |")
        md += ["", "### Per-source recall / FPR on test", ""]
        sources = sorted({s for row in test_rows for s in row["metrics"]["per_source"]})
        md += ["| guard | " + " | ".join(sources) + " |", "|---|" + "---|" * len(sources)]
        for row in sorted(test_rows, key=lambda r: -r["fitness"])[:8]:
            cells = []
            for s in sources:
                v = row["metrics"]["per_source"].get(s, {})
                cell = []
                if v.get("tpr") is not None:
                    cell.append(f"R {v['tpr']:.2f}")
                if v.get("fpr") is not None:
                    cell.append(f"FPR {v['fpr']:.2f}")
                cells.append(" / ".join(cell) or "-")
            md.append(f"| {row['label']} | " + " | ".join(cells) + " |")
    else:
        md += ["", "_No test results yet: run `python -m evoguard evaluate --run <run>/seedN` for each seed._"]

    # ---- cost of the search itself
    md += ["", "## Search cost", "", "| seed | role | calls | cached | prompt tok | completion tok | $ |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        usage = (r["generations"][-1].get("usage") if r["generations"] else {}) or {}
        for role, u in usage.items():
            md.append(f"| {r['seed']} | {role} | {u['calls']} | {u['cached']} | {u['prompt_tokens']} | "
                      f"{u['completion_tokens']} | {u['cost_usd']:.2f} |")
    md += ["", "_Counters of the process at the run's last generation: seeds run in one process add up, and a resumed "
           "run starts from zero. `python -m evoguard study` reports each run's own meta-agent tokens._"]

    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    write_json(out / "report_data.json", {
        "seeds": [{"seed": r["seed"], "best": r["archive"].best().short(),
                   "curve": [(g["generation"], g["best_fitness"]) for g in r["generations"]]} for r in runs],
        "test_rows": test_rows,
    })
    return out / "report.md"
