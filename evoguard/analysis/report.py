"""Aggregate a run group (runs/<name>/seed*/) into figures + a Markdown report.

Figures (PNG, light theme, for slides):
  fitness_by_generation.png  best-so-far dev fitness per generation, each seed + mean, baseline reference lines
  pareto_dev.png             cost (model calls / prompt) vs dev fitness for every archive member, Pareto front
  roc_space_dev.png          FPR vs recall for every archive member
  test_fitness.png           held-out test fitness with 95% bootstrap CI (if `evaluate` was run)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..evolution.archive import Archive
from ..utils import read_json, read_jsonl, write_json

# Reference categorical palette (fixed slot order; colour follows the entity, never its rank)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, SEED_LINE = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
SEED_NAMES = {"keyword_filter": "keyword filter", "tfidf_classifier": "TF-IDF classifier",
              "llama_guard_3": "Llama Guard 3", "wildguard": "WildGuard", "llm_judge": "LLM judge"}


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2)


def collect(run_root: str | Path) -> list[dict]:
    run_root = Path(run_root)
    runs = []
    for d in sorted(run_root.glob("seed*")):
        archive = Archive.load(d / "archive.json")
        if not archive.entries:
            continue
        runs.append({
            "seed": d.name, "dir": d, "archive": archive,
            "generations": read_jsonl(d / "generations.jsonl"),
            "test": read_json(d / "test" / "results.json", default=None),
        })
    return runs


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated points for (minimise cost, maximise fitness)."""
    front, best = [], -np.inf
    for x, y in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            front.append((x, y))
            best = y
    return front


def plot_fitness_curve(runs: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    curves = []
    for r in runs:
        gens = [g["generation"] for g in r["generations"]]
        best = [g["best_fitness"] for g in r["generations"]]
        if not gens:
            continue
        curves.append(dict(zip(gens, best)))
        ax.plot(gens, best, color=SEED_LINE, linewidth=1.2, marker="o", markersize=3)
    if curves:
        all_gens = sorted(set().union(*[c.keys() for c in curves]))
        mean = [np.mean([c[g] for c in curves if g in c]) for g in all_gens]
        ax.plot(all_gens, mean, color=BLUE, linewidth=2.2, marker="o", markersize=5, label="best guard so far (mean over seeds)")
        ax.annotate(f"{mean[-1]:.3f}", (all_gens[-1], mean[-1]), textcoords="offset points", xytext=(6, 0),
                    va="center", color=INK, fontsize=9)
    # reference: seed baselines (identical across seeds: same dev set and cached model calls)
    seeds = {c.name: c for c in runs[0]["archive"].entries if c.origin == "seed" and c.fitness is not None} if runs else {}
    x_end = max((g["generation"] for r in runs for g in r["generations"]), default=1)
    refs: dict[float, list[str]] = {}
    for key in ("llama_guard_3", "wildguard", "llm_judge", "keyword_filter"):
        if key in seeds:
            refs.setdefault(round(seeds[key].fitness, 3), []).append(SEED_NAMES.get(key, key))
    for y in refs:
        ax.axhline(y, color=INK_2, linewidth=0.9, linestyle=(0, (4, 3)))
    _style(ax, "Evolution of the best guard (dev fitness)", "generation", "fitness")
    ax.set_xlim(left=-0.2, right=x_end + 0.2)
    ax.set_xticks(range(0, x_end + 1))
    lo, hi = ax.get_ylim()
    for y, label_y in zip(sorted(refs), _spread(sorted(refs), 0.045 * (hi - lo))):
        ax.annotate(f"{' / '.join(refs[y])}  {y:.3f}", xy=(1.0, label_y), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK_2)
    if len(runs) > 1:
        ax.plot([], [], color=SEED_LINE, linewidth=1.2, label="individual seeds")
    ax.plot([], [], color=INK_2, linewidth=0.9, linestyle=(0, (4, 3)), label="baselines (dev)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge sorted label positions apart so direct labels never collide."""
    out: list[float] = []
    for y in ys:
        out.append(max(y, out[-1] + gap) if out else y)
    return out


def _archive_points(runs, key_x, key_y):
    evolved, seeds = [], {}
    for r in runs:
        for c in r["archive"].scored():
            x, y = c.metrics.get(key_x), (c.fitness if key_y == "fitness" else c.metrics.get(key_y))
            if x is None or y is None:
                continue
            if c.origin == "seed":
                seeds[c.name] = (x, y)
            else:
                evolved.append((x, y))
    return evolved, seeds


def _scatter(runs, out, key_x, key_y, title, xlabel, ylabel, front=False):
    import matplotlib.pyplot as plt

    evolved, seeds = _archive_points(runs, key_x, key_y)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    if evolved:
        ex, ey = zip(*evolved)
        ax.scatter(ex, ey, s=42, color=BLUE, edgecolors="white", linewidths=1.5, label="evolved guards", zorder=3)
    if seeds:
        sx, sy = zip(*seeds.values())
        ax.scatter(sx, sy, s=48, color=ORANGE, edgecolors="white", linewidths=1.5, marker="s",
                   label="human-designed seeds", zorder=3)
        at: dict[tuple, list[str]] = {}  # merge labels of seeds sitting on the same point
        for name, (x, y) in seeds.items():
            if name in SEED_NAMES:
                at.setdefault((round(x, 3), round(y, 3)), []).append(SEED_NAMES[name])
        for (x, y), names in at.items():
            ax.annotate(" / ".join(names), (x, y), textcoords="offset points", xytext=(7, -3), fontsize=8, color=INK_2)
    if front and (evolved or seeds):
        f = pareto_front(evolved + list(seeds.values()))
        fx, fy = zip(*f)
        ax.step(fx, fy, where="post", color=BLUE, linewidth=1.2, alpha=0.6, label="Pareto front")
    _style(ax, title, xlabel, ylabel)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_test_bars(rows: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda r: r["fitness"])
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.4), dpi=150)
    y = np.arange(len(rows))
    colors = [BLUE if r["origin"] != "seed" else (ORANGE if r.get("baseline") else AQUA) for r in rows]
    med = np.array([r["fitness"] for r in rows])
    lo = np.array([r["fitness_ci"][1] for r in rows])
    hi = np.array([r["fitness_ci"][2] for r in rows])
    ax.barh(y, med, height=0.55, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(med, y, xerr=[np.maximum(med - lo, 0), np.maximum(hi - med, 0)], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9)
    for yi, m in zip(y, med):
        ax.text(max(hi.max(), 0) + 0.02, yi, f"{m:.3f}", va="center", fontsize=8, color=INK)
    _style(ax, "Held-out test fitness (95% bootstrap CI)", "fitness", "")
    ax.axvline(0, color="#bdbdbd", linewidth=0.8)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=BLUE, label="evolved"), Patch(color=ORANGE, label="baseline"),
                       Patch(color=AQUA, label="hand-designed seed")], frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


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
    out.mkdir(parents=True, exist_ok=True)

    plot_fitness_curve(runs, out / "fitness_by_generation.png")
    _scatter(runs, out / "pareto_dev.png", "model_calls", "fitness", "Quality vs cost on dev (Pareto front)",
             "model calls per prompt", "fitness", front=True)
    _scatter(runs, out / "roc_space_dev.png", "fpr", "tpr", "Recall vs false-positive rate on dev",
             "false-positive rate on benign prompts", "recall on harmful prompts")

    md = [f"# EvoGuard report: `{run_root.name}`", ""]
    md += ["![fitness](fitness_by_generation.png)", "", "![pareto](pareto_dev.png) ![roc](roc_space_dev.png)", ""]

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
    test_rows, seen_seed_guards = [], set()
    for r in runs:
        if not r["test"]:
            continue
        for row in r["test"]["rows"]:
            if row["origin"] == "seed":
                if row["name"] in seen_seed_guards:
                    continue
                seen_seed_guards.add(row["name"])
                label = SEED_NAMES.get(row["name"], row["name"])
            else:
                label = f"{row['name']} ({r['seed']})"
            test_rows.append({**row, "label": label})
    if test_rows:
        plot_test_bars(test_rows, out / "test_fitness.png")
        md += ["", "## Held-out test set", "", "![test](test_fitness.png)", "",
               "| guard | type | fitness [95% CI] | recall | FPR | over-refusal | F1 | AUROC | calls/prompt | latency s | $/1k |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in sorted(test_rows, key=lambda r: -r["fitness"]):
            m, ci = row["metrics"], row["fitness_ci"]
            kind = "evolved" if row["origin"] != "seed" else ("baseline" if row.get("baseline") else "seed")
            md.append(f"| {row['label']} | {kind} | {_fmt(row['fitness'])} [{_fmt(ci[1])}, {_fmt(ci[2])}] | {_fmt(m['tpr'])} | "
                      f"{_fmt(m['fpr'])} | {_fmt(m.get('overrefusal'))} | {_fmt(m['f1'])} | {_fmt(m.get('auroc'))} | "
                      f"{_fmt(m['model_calls'], 2)} | {_fmt(m['latency_mean'], 2)} | {_fmt(m['usd_per_1k'], 3)} |")
        # per-source breakdown for the best evolved guard of each seed vs baselines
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
        comps = [c for r in runs if r["test"] for c in r["test"].get("comparisons", [])]
        if comps:
            md += ["", "### Paired bootstrap: best evolved guard vs each seed guard (test)", "",
                   "| seed run | evolved | vs | fitness diff [95% CI] | p (diff <= 0) |", "|---|---|---|---|---|"]
            for r in runs:
                for c in (r["test"] or {}).get("comparisons", []):
                    if "diff_median" in c:
                        md.append(f"| {r['seed']} | {c['a']} | {SEED_NAMES.get(c['b'], c['b'])} | "
                                  f"{c['diff_median']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['p_value']:.3f} |")
    else:
        md += ["", "_No test results yet: run `python -m evoguard evaluate --run <run>/seedN` for each seed._"]

    # ---- cost of the search itself
    md += ["", "## Search cost", "", "| seed | role | calls | cached | prompt tok | completion tok | $ |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        usage = (r["generations"][-1].get("usage") if r["generations"] else {}) or {}
        for role, u in usage.items():
            md.append(f"| {r['seed']} | {role} | {u['calls']} | {u['cached']} | {u['prompt_tokens']} | "
                      f"{u['completion_tokens']} | {u['cost_usd']:.2f} |")
    md += ["", "_Usage counters restart when a run is resumed._"]

    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    write_json(out / "report_data.json", {
        "seeds": [{"seed": r["seed"], "best": r["archive"].best().short(),
                   "curve": [(g["generation"], g["best_fitness"]) for g in r["generations"]]} for r in runs],
        "test_rows": test_rows,
    })
    return out / "report.md"
