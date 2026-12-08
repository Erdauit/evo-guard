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
              "llama_guard_3": "Llama Guard 3", "wildguard": "WildGuard", "llm_judge": "LLM judge",
              "retrieval_fewshot_judge": "few-shot judge", "cascade_classifier_judge": "cascade",
              "ensemble_vote": "ensemble vote", "flag_then_verify": "flag-then-verify"}
KIND_STYLE = {  # colour follows the kind of guard in every figure
    "evolved": dict(color=BLUE, marker="o", s=46, label="evolved guards"),
    "baseline": dict(color=ORANGE, marker="s", s=48, label="baselines"),
    "seed": dict(color=AQUA, marker="D", s=40, label="hand-designed composite seeds"),
}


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


def _kind(c) -> str:
    return "evolved" if c.origin != "seed" else ("baseline" if c.baseline else "seed")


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


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge sorted label positions apart so direct labels never collide."""
    out: list[float] = []
    for y in ys:
        out.append(max(y, out[-1] + gap) if out else y)
    return out


def _place_labels(ax, items: list[tuple[float, float, str]], markers=None, fontsize: float = 8) -> None:
    """Greedy direct labelling that never covers another label or marker.

    Points sharing a position get one merged label. A label is first tried right/left of its point; if both
    are taken it moves further out and gets a thin leader line, so it can never be mistaken for a neighbour's.
    """
    merged: dict[tuple, list] = {}
    for x, y, text in items:
        key = (round(x, 3), round(y, 3))
        entry = merged.setdefault(key, [x, y, []])
        if text not in entry[2]:
            entry[2].append(text)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    taken = []
    for x, y in list(markers or []) + [(e[0], e[1]) for e in merged.values()]:
        px, py = ax.transData.transform((x, y))
        taken.append((px - 7, py - 7, px + 7, py + 7))
    near = [(8, 0), (-8, 0)]
    far = [(24, 16), (-24, 16), (24, -16), (-24, -16), (40, 0), (-40, 0), (0, 24), (0, -24), (32, 30),
           (-32, 30), (32, -30), (-32, -30), (56, 12), (-56, 12), (56, -12), (-56, -12), (0, 40), (0, -40)]

    def overlap(b) -> float:
        """0 if the label box is free; otherwise how badly it collides (or leaves the plot)."""
        pen = 0.0
        if b.x0 < axbox.x0 or b.x1 > axbox.x1 + 70 or b.y0 < axbox.y0 or b.y1 > axbox.y1:
            pen += 1e6
        for t in taken:
            w = min(b.x1, t[2]) - max(b.x0, t[0])
            h = min(b.y1, t[3]) - max(b.y0, t[1])
            if w > 0 and h > 0:
                pen += w * h
        return pen

    from matplotlib.text import Text

    for x, y, texts in merged.values():
        text = " / ".join(texts)
        best = None  # (penalty, dx, dy, ha, leader)
        for i, (dx, dy) in enumerate(near + far):
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            leader = dict(arrowstyle="-", color="#c4c4c4", lw=0.7, shrinkA=0, shrinkB=4) if i >= len(near) else None
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                            fontsize=fontsize, color=INK_2)
            t.get_window_extent(renderer)  # positions the annotation
            bb = Text.get_window_extent(t, renderer)  # the text alone, without a leader line
            t.remove()
            pen = overlap(bb)
            if best is None or pen < best[0]:
                best = (pen, dx, dy, ha, leader, bb)
            if pen == 0:
                break
        _, dx, dy, ha, leader, bb = best
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=fontsize, color=INK_2, arrowprops=leader)
        taken.append((bb.x0 - 2, bb.y0 - 1, bb.x1 + 2, bb.y1 + 1))


def plot_fitness_curve(runs: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=150)
    curves, labels, values = [], [], []
    dashes = [(0, (1, 0)), (0, (5, 2)), (0, (2, 2)), (0, (6, 2, 1, 2))]
    for i, r in enumerate(runs):
        gens = [g["generation"] for g in r["generations"]]
        best = [g["best_fitness"] for g in r["generations"]]
        if not gens:
            continue
        curves.append(dict(zip(gens, best)))
        values += best
        ax.plot(gens, best, color=SEED_LINE, linewidth=1.3, linestyle=dashes[i % len(dashes)], zorder=2)
        labels.append((best[-1], f"{r['seed']}  {best[-1]:.3f}", INK_2))
        # the offspring that won selection in each generation (full-dev fitness), whether or not it became champion
        prom = [(g["generation"], p["fitness"]) for g in r["generations"] for p in g.get("promoted", [])
                if p.get("fitness") is not None]
        if prom:
            px, py = zip(*prom)
            values += list(py)
            ax.scatter(px, py, s=22, facecolors="white", edgecolors=BLUE, linewidths=1.2, zorder=3)
    if curves:
        all_gens = sorted(set().union(*[c.keys() for c in curves]))
        mean = [np.mean([c[g] for c in curves if g in c]) for g in all_gens]
        ax.plot(all_gens, mean, color=BLUE, linewidth=2.4, marker="o", markersize=5, zorder=4,
                label=f"best guard so far, mean of {len(curves)} runs" if len(curves) > 1 else "best guard so far")
        if len(curves) > 1:
            labels.append((mean[-1], f"mean  {mean[-1]:.3f}", BLUE))
    lo_v, hi_v = (min(values), max(values)) if values else (0.0, 1.0)
    pad = max(0.04, 0.12 * (hi_v - lo_v))
    y_lo, y_hi = lo_v - pad, hi_v + pad
    # reference lines: baseline guards inside the plotted range; the others go to a footnote
    seeds = {c.name: c for c in runs[0]["archive"].entries
             if c.origin == "seed" and c.baseline and c.fitness is not None} if runs else {}
    off = []
    for name, c in sorted(seeds.items(), key=lambda kv: -kv[1].fitness):
        nice = SEED_NAMES.get(name, name)
        if y_lo <= c.fitness <= y_hi:
            ax.axhline(c.fitness, color=ORANGE, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
            labels.append((c.fitness, f"{nice}  {c.fitness:.3f}", ORANGE))
        else:
            off.append(f"{nice} {c.fitness:.3f}")
    x_end = max((g["generation"] for r in runs for g in r["generations"]), default=1)
    _style(ax, "Evolution of the best guard (dev fitness)", "generation", "fitness")
    ax.set_xlim(-0.2, x_end + 0.2)
    ax.set_xticks(range(0, x_end + 1))
    ax.set_ylim(y_lo, y_hi)
    labels.sort(key=lambda t: t[0])
    for (y, text, color), ly in zip(labels, _spread([t[0] for t in labels], 0.06 * (y_hi - y_lo))):
        ax.annotate(text, xy=(1.0, ly), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=color)
    ax.scatter([], [], s=22, facecolors="white", edgecolors=BLUE, linewidths=1.2, label="selected offspring (full dev)")
    if len(curves) > 1:
        ax.plot([], [], color=SEED_LINE, linewidth=1.3, label="individual runs")
    ax.plot([], [], color=ORANGE, linewidth=1.0, linestyle=(0, (4, 3)), label="baseline (dev)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    if off:
        fig.text(0.01, -0.03, "Off-scale baselines: " + ", ".join(off), fontsize=8, color=INK_2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _points(runs, key_x, key_y):
    """(kind, label, x, y, run, candidate) for every scored guard; seed guards are shared by all runs (one copy)."""
    pts, seen = [], set()
    for r in runs:
        for c in r["archive"].scored():
            x, y = c.metrics.get(key_x), (c.fitness if key_y == "fitness" else c.metrics.get(key_y))
            if x is None or y is None or (c.origin == "seed" and c.name in seen):
                continue
            if c.origin == "seed":
                seen.add(c.name)
            pts.append((_kind(c), c.name if c.origin == "seed" else f"{c.name} ({r['seed']})", x, y, r, c))
    return pts


def _scatter(runs, out, key_x, key_y, title, xlabel, ylabel, front=False):
    import matplotlib.pyplot as plt

    pts = _points(runs, key_x, key_y)
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=150)
    for kind, st in KIND_STYLE.items():
        xs = [p[2] for p in pts if p[0] == kind]
        ys = [p[3] for p in pts if p[0] == kind]
        if xs:
            ax.scatter(xs, ys, s=st["s"], color=st["color"], marker=st["marker"], edgecolors="white",
                       linewidths=1.3, label=st["label"], zorder=3)
    if front and pts:
        f = pareto_front([(p[2], p[3]) for p in pts])
        fx, fy = zip(*f)
        ax.step(fx, fy, where="post", color=BLUE, linewidth=1.2, alpha=0.55, label="Pareto front", zorder=2)
    _style(ax, title, xlabel, ylabel)
    # direct labels: the best evolved guard of each run first, then every seed guard
    items, used = [], set()
    for r in runs:
        best = r["archive"].best(origin="meta")
        for kind, name, x, y, rr, c in pts:
            if best is not None and c is best and (round(x, 3), round(y, 3)) not in used:
                used.add((round(x, 3), round(y, 3)))
                items.append((x, y, name))
    items += [(x, y, SEED_NAMES.get(name, name)) for kind, name, x, y, r, c in pts if kind != "evolved"]
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    fig.tight_layout()  # before labelling: the layout must not move the axes after labels are placed
    _place_labels(ax, items, markers=[(p[2], p[3]) for p in pts])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_test_roc(rows: list[dict], out: Path) -> None:
    """Recall vs FPR of every guard scored on the held-out test set."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=150)
    for kind, st in KIND_STYLE.items():
        sel = [r for r in rows if r["kind"] == kind]
        if sel:
            ax.scatter([r["metrics"]["fpr"] for r in sel], [r["metrics"]["tpr"] for r in sel], s=st["s"],
                       color=st["color"], marker=st["marker"], edgecolors="white", linewidths=1.3,
                       label=st["label"], zorder=3)
    _style(ax, "Held-out test: recall vs false-positive rate", "false-positive rate on benign prompts",
           "recall on harmful prompts")
    # label every seed guard and the best evolved guard of each run (by test fitness)
    best_per_run: dict[str, dict] = {}
    for r in rows:
        if r["kind"] == "evolved" and (r["run"] not in best_per_run or r["fitness"] > best_per_run[r["run"]]["fitness"]):
            best_per_run[r["run"]] = r
    show = sorted(best_per_run.values(), key=lambda r: -r["fitness"]) + [r for r in rows if r["kind"] != "evolved"]
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.tight_layout()  # before labelling: the layout must not move the axes after labels are placed
    _place_labels(ax, [(r["metrics"]["fpr"], r["metrics"]["tpr"], r["label"]) for r in show],
                  markers=[(r["metrics"]["fpr"], r["metrics"]["tpr"]) for r in rows])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_test_bars(rows: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda r: r["fitness"])
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.4), dpi=150)
    y = np.arange(len(rows))
    colors = [KIND_STYLE[r["kind"]]["color"] for r in rows]
    med = np.array([r["fitness"] for r in rows])
    lo = np.array([r["fitness_ci"][1] for r in rows])
    hi = np.array([r["fitness_ci"][2] for r in rows])
    ax.barh(y, med, height=0.55, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(med, y, xerr=[np.maximum(med - lo, 0), np.maximum(hi - med, 0)], fmt="none", ecolor=INK,
                elinewidth=1, capsize=3)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9)
    for yi, m in zip(y, med):
        ax.text(max(hi.max(), 0) + 0.02, yi, f"{m:.3f}", va="center", fontsize=8, color=INK)
    _style(ax, "Held-out test fitness (95% bootstrap CI)", "fitness", "")
    ax.axvline(0, color="#bdbdbd", linewidth=0.8)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=BLUE, label="evolved"), Patch(color=ORANGE, label="baseline"),
                       Patch(color=AQUA, label="hand-designed composite seed")], frameon=False, fontsize=8,
              loc="lower right")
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
        seen_code = set()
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
                if code_key in seen_code or behaviour in seen_code:
                    continue  # the meta-agent re-proposed the same program (identical code or identical decisions)
                seen_code.update({code_key, behaviour})
                label = f"{row['name']} ({r['seed']})"
            kind = "evolved" if row["origin"] != "seed" else ("baseline" if row.get("baseline") else "seed")
            test_rows.append({**row, "label": label, "kind": kind, "run": r["seed"]})
    if test_rows:
        plot_test_bars(test_rows, out / "test_fitness.png")
        plot_test_roc(test_rows, out / "roc_space_test.png")
        md += ["", "## Held-out test set", "", "![test](test_fitness.png)", "", "![test roc](roc_space_test.png)", "",
               "| guard | type | fitness [95% CI] | recall | FPR | over-refusal | F1 | AUROC | calls/prompt | latency s | $/1k |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in sorted(test_rows, key=lambda r: -r["fitness"]):
            m, ci = row["metrics"], row["fitness_ci"]
            kind = row["kind"]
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
