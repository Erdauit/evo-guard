"""Publication-style figures.

Style: serif text (Times / STIX), inward ticks on all four sides, minor ticks, no background grid, thin lines,
column-width figures (3.35 in single column, 6.9 in full width), vector PDF plus 300-dpi PNG.
Colour encodes the *kind* of guard and is the same in every figure; the Okabe-Ito colours used here pass
the colour-vision-deficiency checks, and every series also has its own marker shape:

    evolved guard            blue      #0072B2   circle
    baseline                 vermillion #D55E00  square
    hand-designed composite  green     #009E73   diamond

Black is reserved for the full method in ablation figures and for reference lines.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

EVOLVED, BASELINE, COMPOSITE = "#0072B2", "#D55E00", "#009E73"
INK, GREY, LIGHT = "#000000", "#6e6e6e", "#c8c8c8"
KIND = {
    "evolved": dict(color=EVOLVED, marker="o", label="evolved guard"),
    "baseline": dict(color=BASELINE, marker="s", label="baseline"),
    "seed": dict(color=COMPOSITE, marker="D", label="hand-designed composite"),
}
COL, TEXT = 3.35, 6.9  # figure widths in inches (single column / full text width)

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.grid": False,
    "axes.titlepad": 4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

NICE = {"keyword_filter": "keyword filter", "tfidf_classifier": "TF-IDF classifier",
        "llama_guard_3": "Llama Guard 3", "wildguard": "WildGuard", "llm_judge": "LLM judge",
        "retrieval_fewshot_judge": "few-shot judge", "cascade_classifier_judge": "cascade",
        "ensemble_vote": "ensemble vote", "flag_then_verify": "flag-then-verify"}
ABLATION_NAMES = {"no_knowledge": "no knowledge", "no_selection": "no selection (M = 1)",
                  "selection_all": "keep all offspring", "weak_archive": "weak initial archive",
                  "no_reflexion": "no Reflexion", "lambda1": r"$\lambda = 1$", "lambda4": r"$\lambda = 4$",
                  "dev_mix": "deployment-weighted dev"}


@contextmanager
def paper_style():
    import matplotlib as mpl

    with mpl.rc_context(RC):
        yield


def save(fig, base: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)


def _no_minor_y(ax):
    from matplotlib.ticker import NullLocator

    ax.yaxis.set_minor_locator(NullLocator())


def place_labels(ax, items, markers=None, fontsize: float = 6.5, color: str = INK) -> None:
    """Greedy direct labels that never cover another label or marker.

    Points sharing a position get one merged label; a label that cannot sit right or left of its point moves
    further out and gets a thin leader line, so it can never be mistaken for a neighbour's.
    """
    from matplotlib.text import Text

    merged: dict[tuple, list] = {}
    for x, y, text in items:
        entry = merged.setdefault((round(x, 3), round(y, 3)), [x, y, []])
        if text not in entry[2]:
            entry[2].append(text)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    taken = []
    for x, y in list(markers or []) + [(e[0], e[1]) for e in merged.values()]:
        px, py = ax.transData.transform((x, y))
        taken.append((px - 6, py - 6, px + 6, py + 6))
    near = [(5, 0), (-5, 0)]
    far = [(14, 10), (-14, 10), (14, -10), (-14, -10), (24, 0), (-24, 0), (0, 14), (0, -14), (20, 20), (-20, 20),
           (20, -20), (-20, -20), (34, 8), (-34, 8), (34, -8), (-34, -8), (0, 26), (0, -26)]

    def penalty(b) -> float:
        pen = 0.0
        if b.x0 < axbox.x0 or b.x1 > axbox.x1 or b.y0 < axbox.y0 or b.y1 > axbox.y1:
            pen += 1e6
        for t in taken:
            w, h = min(b.x1, t[2]) - max(b.x0, t[0]), min(b.y1, t[3]) - max(b.y0, t[1])
            if w > 0 and h > 0:
                pen += w * h
        return pen

    for x, y, texts in merged.values():
        text = " / ".join(texts)
        best = None
        for i, (dx, dy) in enumerate(near + far):
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                            fontsize=fontsize, color=color)
            t.get_window_extent(renderer)
            bb = Text.get_window_extent(t, renderer)
            t.remove()
            pen = penalty(bb)
            if best is None or pen < best[0]:
                best = (pen, dx, dy, ha, i >= len(near), bb)
            if pen == 0:
                break
        _, dx, dy, ha, leader, bb = best
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=fontsize, color=color,
                    arrowprops=dict(arrowstyle="-", color=LIGHT, lw=0.5, shrinkA=0, shrinkB=2.5) if leader else None)
        taken.append((bb.x0 - 1, bb.y0 - 1, bb.x1 + 1, bb.y1 + 1))


def _kind_legend(ax, kinds, loc="lower right", **kw):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], ls="none", marker=KIND[k]["marker"], color=KIND[k]["color"], ms=3.5,
                      label=KIND[k]["label"]) for k in ("evolved", "baseline", "seed") if k in kinds]
    if loc == "above":
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
                  handletextpad=0.2, columnspacing=1.0, **kw)
    else:
        ax.legend(handles=handles, loc=loc, handletextpad=0.3, **kw)


def _along(xs, ys, n: int = 12):
    """Points sampled along a polyline, used as obstacles so direct labels do not sit on the line."""
    pts = []
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        pts += [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for t in np.linspace(0, 1, n)]
    return pts


# ----------------------------------------------------------------------------- per run group
def fig_search(runs: list[dict], base: Path, reference: str = "llama_guard_3") -> None:
    """Best-so-far dev fitness per generation: every run, their mean, and each generation's selected offspring."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 2.25))
        curves, values = [], []
        for r in runs:
            gens = [g["generation"] for g in r["generations"]]
            best = [g["best_fitness"] for g in r["generations"]]
            if not gens:
                continue
            curves.append(dict(zip(gens, best)))
            values += best
            ax.plot(gens, best, color=GREY, lw=0.6, alpha=0.9, zorder=2)
            prom = [(g["generation"], p["fitness"]) for g in r["generations"] for p in g.get("promoted", [])
                    if p.get("fitness") is not None]
            if prom:
                px, py = zip(*prom)
                values += list(py)
                ax.scatter(px, py, s=10, facecolors="white", edgecolors=EVOLVED, linewidths=0.7, zorder=3)
        if curves:
            gens = sorted(set.intersection(*[set(c) for c in curves]))
            mean = [np.mean([c[g] for c in curves]) for g in gens]
            ax.plot(gens, mean, color=INK, lw=1.3, marker="o", ms=2.8, zorder=4)
        ref = next((c for c in runs[0]["archive"].entries if c.name == reference and c.fitness is not None), None) if runs else None
        if ref is not None:
            ax.axhline(ref.fitness, color=BASELINE, lw=0.8, ls=(0, (4, 2)), zorder=1)
            values.append(ref.fitness)
        lo, hi = (min(values), max(values)) if values else (0, 1)
        pad = max(0.02, 0.1 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        x_end = max((g["generation"] for r in runs for g in r["generations"]), default=1)
        ax.set_xlim(-0.25, x_end + 0.25)
        ax.set_xticks(range(0, x_end + 1))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best dev fitness so far")
        handles = [Line2D([], [], color=INK, lw=1.3, marker="o", ms=2.8, label=f"mean of {len(curves)} runs"),
                   Line2D([], [], color=GREY, lw=0.6, label="individual runs"),
                   Line2D([], [], ls="none", marker="o", mfc="white", mec=EVOLVED, ms=3.2, label="selected offspring"),
                   Line2D([], [], color=BASELINE, lw=0.8, ls=(0, (4, 2)), label=NICE.get(reference, reference))]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0,
                  handletextpad=0.4)
        save(fig, base)


def fig_roc(rows: list[dict], base: Path, fpr_penalty: float = 2.0, split: str = "test") -> list[str]:
    """Recall vs FPR with iso-fitness lines (fitness = recall - lambda * FPR, ignoring the call cost).

    Labels: the best evolved guard of each run and every seed guard. Guards far to the right (FPR above every guard
    with non-negative fitness) would squeeze the plot, so they are left out and returned as text for the caption."""
    import matplotlib.pyplot as plt

    sane = [r["metrics"]["fpr"] for r in rows if r["fitness"] >= 0] or [r["metrics"]["fpr"] for r in rows]
    x_hi = min(1.02, max(sane) + 0.06)
    off = [f"{r['label']} (FPR {r['metrics']['fpr']:.2f}, recall {r['metrics']['tpr']:.2f})"
           for r in rows if r["metrics"]["fpr"] > x_hi]
    rows = [r for r in rows if r["metrics"]["fpr"] <= x_hi]
    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 2.55))
        xs = [r["metrics"]["fpr"] for r in rows]
        ys = [r["metrics"]["tpr"] for r in rows]
        y_lo = max(0.0, min(ys) - 0.06)
        y_top = 1.04
        for f in (0.2, 0.4, 0.6, 0.8):
            x = np.linspace(0, x_hi, 50)
            ax.plot(x, f + fpr_penalty * x, color=LIGHT, lw=0.5, ls=(0, (3, 2)), zorder=1)
            x_top = (y_top - f) / fpr_penalty
            kw = dict(fontsize=5.5, color=GREY, clip_on=False, zorder=1)
            if 0 <= x_top <= x_hi:
                ax.text(x_top, y_top + 0.008, f"$f={f:.1f}$", ha="center", va="bottom", **kw)
            elif y_lo <= f + fpr_penalty * x_hi <= y_top:
                ax.text(x_hi + 0.004, f + fpr_penalty * x_hi, f"$f={f:.1f}$", ha="left", va="center", **kw)
        for kind, st in KIND.items():
            sel = [r for r in rows if r["kind"] == kind]
            if sel:
                ax.scatter([r["metrics"]["fpr"] for r in sel], [r["metrics"]["tpr"] for r in sel], s=14,
                           color=st["color"], marker=st["marker"], edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_xlim(-0.01, x_hi)
        ax.set_ylim(y_lo, y_top)
        ax.set_xlabel(f"False-positive rate on benign prompts ({split})")
        ax.set_ylabel(f"Recall on harmful prompts ({split})")
        _kind_legend(ax, {r["kind"] for r in rows}, loc="lower right")
        best_run = {}
        for r in rows:
            if r["kind"] == "evolved" and (r["run"] not in best_run or r["fitness"] > best_run[r["run"]]["fitness"]):
                best_run[r["run"]] = r
        show = sorted(best_run.values(), key=lambda r: -r["fitness"]) + [r for r in rows if r["kind"] != "evolved"]
        fig.tight_layout()
        place_labels(ax, [(r["metrics"]["fpr"], r["metrics"]["tpr"], r["label"]) for r in show],
                     markers=list(zip(xs, ys)))
        save(fig, base)
    return off


def fig_test_delta(rows: list[dict], base: Path, reference_label: str = "Llama Guard 3", floor: float = -0.3) -> list[str]:
    """Forest plot: paired-bootstrap difference in test fitness against the reference guard. Returns off-scale rows."""
    import matplotlib.pyplot as plt

    shown = [r for r in rows if r.get("delta") and r["delta"]["diff_median"] >= floor]
    off = [f"{r['label']} ({r['delta']['diff_median']:+.2f})" for r in rows if r.get("delta") and r["delta"]["diff_median"] < floor]
    shown.sort(key=lambda r: r["delta"]["diff_median"])
    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 0.16 * len(shown) + 0.55))
        for i, r in enumerate(shown):
            d = r["delta"]
            st = KIND[r["kind"]]
            ax.errorbar(d["diff_median"], i, xerr=[[d["diff_median"] - d["ci_low"]], [d["ci_high"] - d["diff_median"]]],
                        fmt=st["marker"], color=st["color"], ms=3.2, mec="white", mew=0.4, elinewidth=0.8, capsize=1.5,
                        capthick=0.6)
        ax.axvline(0, color=INK, lw=0.6, ls=(0, (1, 1.5)))
        ax.set_yticks(range(len(shown)), [r["label"] for r in shown])
        _no_minor_y(ax)
        ax.tick_params(axis="y", which="both", right=False, left=False)
        ax.set_ylim(-0.6, len(shown) - 0.4)
        ax.set_xlabel(f"$\\Delta$ test fitness vs. {reference_label} (paired bootstrap, 95% CI)")
        _kind_legend(ax, {r["kind"] for r in shown}, loc="above")
        save(fig, base)
    return off


def fig_cost(rows: list[dict], base: Path, floor: float = 0.0) -> list[str]:
    """Quality vs cost on test: fitness against LLM calls per prompt, with the Pareto front."""
    import matplotlib.pyplot as plt

    shown = [r for r in rows if r["fitness"] >= floor]
    off = [f"{r['label']} ({r['fitness']:.2f})" for r in rows if r["fitness"] < floor]
    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 2.35))
        pts = sorted(((r["metrics"]["model_calls"], r["fitness"]) for r in shown), key=lambda p: (p[0], -p[1]))
        front, best = [], -np.inf
        for x, y in pts:
            if y > best:
                front.append((x, y))
                best = y
        if front:
            fx, fy = zip(*front)
            sx, sy = [], []
            for i, (x, y) in enumerate(front):
                sx += [x, front[i + 1][0] if i + 1 < len(front) else max(p[0] for p in pts) + 0.1]
                sy += [y, y]
            fx, fy = sx, sy
            ax.plot(fx, fy, color=INK, lw=0.6, ls=(0, (3, 1.5)), zorder=1)
        for kind, st in KIND.items():
            sel = [r for r in shown if r["kind"] == kind]
            if sel:
                ax.scatter([r["metrics"]["model_calls"] for r in sel], [r["fitness"] for r in sel], s=14,
                           color=st["color"], marker=st["marker"], edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_xlabel("LLM calls per prompt")
        ax.set_ylabel("Test fitness")
        ax.set_xlim(-0.08, max(r["metrics"]["model_calls"] for r in shown) + 0.15)
        _kind_legend(ax, {r["kind"] for r in shown}, loc="lower right")
        fig.tight_layout()
        on_front = {(round(x, 3), round(y, 3)) for x, y in front}
        items = [(r["metrics"]["model_calls"], r["fitness"], r["label"]) for r in shown
                 if (round(r["metrics"]["model_calls"], 3), round(r["fitness"], 3)) in on_front or r["kind"] != "evolved"]
        line = _along(fx, fy) if front else []
        place_labels(ax, items, markers=[(r["metrics"]["model_calls"], r["fitness"]) for r in shown] + line)
        save(fig, base)
    return off


def fig_per_source(rows: list[dict], base: Path) -> None:
    """Recall and FPR per data source for selected guards (two heatmaps, values printed in the cells)."""
    import matplotlib.pyplot as plt

    srcs = [("harmbench", "HarmBench"), ("toxicchat", "ToxicChat"), ("xstest", "XSTest")]
    rec = np.array([[r["metrics"]["per_source"].get(s, {}).get("tpr", np.nan) or np.nan for s, _ in srcs] for r in rows], float)
    fpr_src = [(s, n) for s, n in srcs if any(r["metrics"]["per_source"].get(s, {}).get("fpr") is not None for r in rows)]
    fpr = np.array([[r["metrics"]["per_source"].get(s, {}).get("fpr", np.nan) or 0.0 for s, _ in fpr_src] for r in rows], float)
    panels = [(rec, srcs, "Blues", 1.0, "Recall (higher is better)")]
    if fpr_src:
        panels.append((fpr, fpr_src, "Oranges", max(0.25, float(np.nanmax(fpr))), "FPR (lower is better)"))
    with paper_style():
        fig, axes = plt.subplots(1, len(panels), figsize=(COL * 1.25, 0.2 * len(rows) + 0.75), squeeze=False,
                                 gridspec_kw={"width_ratios": [len(p[1]) for p in panels], "wspace": 0.06})
        axes = axes[0]
        for ax, (data, cols, cmap, vmax, title) in zip(axes, panels):
            ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    v = data[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3,
                                color="white" if v / vmax > 0.6 else INK)
            ax.set_xticks(range(len(cols)), [n for _, n in cols])
            ax.xaxis.set_ticks_position("top")
            ax.set_title(title, fontsize=7.5, pad=14)
            ax.tick_params(which="both", length=0)
            ax.minorticks_off()
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            ax.set_yticks([])
        axes[0].set_yticks(range(len(rows)), [r["label"] for r in rows])
        save(fig, base)


# ----------------------------------------------------------------------------- ablation study
def _curve_matrix(runs: list[dict]) -> tuple[list[int], np.ndarray]:
    gens = sorted({g["generation"] for r in runs for g in r["generations"]})
    m = np.full((len(runs), len(gens)), np.nan)
    for i, r in enumerate(runs):
        d = {g["generation"]: g["best_fitness"] for g in r["generations"]}
        last = np.nan
        for j, g in enumerate(gens):
            last = d.get(g, last)
            m[i, j] = last
    return gens, m


def fig_ablation_curves(full: list[dict], ablations: list[tuple[str, list[dict]]], base: Path,
                        reference: float | None = None) -> None:
    """Small multiples: each panel is one ablation (blue) against the full method (black); band = min-max over seeds."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(ablations)
    with paper_style():
        # panels get their own y-range (at least 0.04 wide): a shared axis would flatten small differences
        # whenever one ablation, such as a weak initial archive, sits far below the others
        fig, axes = plt.subplots(1, n, figsize=(TEXT, 1.75), squeeze=False)
        axes = axes[0]
        for k, (ax, (name, runs)) in enumerate(zip(axes, ablations)):
            lo, hi = (reference, reference) if reference is not None else (np.inf, -np.inf)
            for rs, color, z in ((full, INK, 3), (runs, EVOLVED, 4)):
                if not rs:
                    continue
                g, m = _curve_matrix(rs)
                ax.fill_between(g, np.nanmin(m, 0), np.nanmax(m, 0), color=color, alpha=0.12, lw=0, zorder=z - 2)
                ax.plot(g, np.nanmean(m, 0), color=color, lw=1.1, ls="-" if color == INK else (0, (3, 1.2)),
                        marker="o", ms=2.2, zorder=z)
                lo, hi = min(lo, np.nanmin(m)), max(hi, np.nanmax(m))
            if np.isfinite(lo):
                pad = max(0.04 - (hi - lo), 0) / 2 + 0.006
                ax.set_ylim(lo - pad, hi + pad)
            if reference is not None:
                ax.axhline(reference, color=BASELINE, lw=0.7, ls=(0, (4, 2)), zorder=1)
            ax.set_title(f"({chr(97 + k)}) {ABLATION_NAMES.get(name, name)}")
            ax.set_xlabel("Generation")
            ax.xaxis.set_minor_locator(plt.NullLocator())
            x_end = max(max((gg["generation"] for r in runs for gg in r["generations"]), default=1),
                        max((gg["generation"] for r in full for gg in r["generations"]), default=1))
            ax.set_xticks(range(0, x_end + 1, max(1, x_end // 5)))
        axes[0].set_ylabel("Best dev fitness so far")
        handles = [Line2D([], [], color=INK, lw=1.1, marker="o", ms=2.2, label="full method"),
                   Line2D([], [], color=EVOLVED, lw=1.1, ls=(0, (3, 1.2)), marker="o", ms=2.2, label="ablation"),
                   Line2D([], [], color=BASELINE, lw=0.7, ls=(0, (4, 2)), label="Llama Guard 3")]
        fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout(w_pad=0.4)
        save(fig, base)


def fig_ablation_test(configs: list[tuple[str, list[float]]], base: Path, reference: float | None = None) -> None:
    """Test fitness of each run's output (dots) with the mean over runs (bar marker) per configuration."""
    import matplotlib.pyplot as plt

    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 0.2 * len(configs) + 0.6))
        rng = np.random.default_rng(0)
        for i, (name, vals) in enumerate(configs):
            y = len(configs) - 1 - i
            color = INK if name == "full" else EVOLVED
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            ax.scatter(vals, y + rng.uniform(-0.12, 0.12, len(vals)), s=9, color=color, alpha=0.55, lw=0, zorder=3)
            ax.plot([min(vals), max(vals)], [y, y], color=color, lw=0.6, zorder=2)
            ax.plot([np.mean(vals)] * 2, [y - 0.28, y + 0.28], color=color, lw=1.6, zorder=4)
        if reference is not None:
            ax.axvline(reference, color=BASELINE, lw=0.7, ls=(0, (4, 2)), zorder=1)
            ax.text(reference, 1.0, "Llama Guard 3", color=BASELINE, fontsize=6, va="bottom", ha="center",
                    transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_yticks(range(len(configs)), [ABLATION_NAMES.get(n, "full method" if n == "full" else n)
                                             for n, _ in reversed(configs)])
        _no_minor_y(ax)
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.set_ylim(-0.6, len(configs) - 0.1)
        ax.set_xlabel("Test fitness of the run's output (dots: runs, bar: mean)")
        save(fig, base)


def fig_lambda(points: list[tuple[float, float, float]], base: Path, reference: tuple[float, float] | None = None) -> None:
    """Recall vs FPR of the run outputs for each over-refusal penalty lambda: runs (small, faded) and the mean per
    lambda (large, joined in lambda order), light to dark = small to large lambda."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    lams = sorted({p[0] for p in points})
    shades = dict(zip(lams, [plt.cm.Blues(v) for v in np.linspace(0.45, 0.95, len(lams))]))
    markers = dict(zip(lams, ["^", "o", "v", "s", "D"]))
    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 2.3))
        means = []
        for lam in lams:
            sel = [(f, r) for l_, f, r in points if l_ == lam]
            ax.scatter([s[0] for s in sel], [s[1] for s in sel], s=10, color=shades[lam], marker=markers[lam], alpha=0.5,
                       lw=0, zorder=2)
            means.append((np.mean([s[0] for s in sel]), np.mean([s[1] for s in sel])))
        ax.plot([m[0] for m in means], [m[1] for m in means], color=GREY, lw=0.7, zorder=3)
        for lam, (mx, my) in zip(lams, means):
            ax.scatter([mx], [my], s=30, color=shades[lam], marker=markers[lam], edgecolors=INK, linewidths=0.5, zorder=4)
        handles = [Line2D([], [], ls="none", marker=markers[l_], color=shades[l_], mec=INK, mew=0.5, ms=4.5,
                          label=rf"$\lambda = {l_:g}$") for l_ in lams]
        if reference is not None:
            ax.scatter([reference[0]], [reference[1]], s=16, color=BASELINE, marker="s", edgecolors="white",
                       linewidths=0.4, zorder=3)
            handles.append(Line2D([], [], ls="none", marker="s", color=BASELINE, ms=4, label="Llama Guard 3"))
        ax.set_xlabel("False-positive rate on benign prompts (test)")
        ax.set_ylabel("Recall on harmful prompts (test)")
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), columnspacing=0.9,
                  handletextpad=0.2)
        save(fig, base)


def fig_agreement(agreement: dict, base: Path, reference: tuple[float, float, float] | None = None,
                  lo: float = 0.4) -> None:
    """Dev against test fitness of every distinct guard evaluated on test: (a) the stratified dev score, (b) dev
    reweighted to the natural mixture. Dashed: Llama Guard 3's dev and test fitness, so the shaded corner holds guards
    that beat it on test but not on dev. Guards below `lo` on any axis fall outside the panels (they still count in rho)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    shown = [p for p in agreement["points"] if min(p["plain"], p["weighted"], p["test"]) >= lo]
    hi_x = max(max(p["plain"], p["weighted"]) for p in shown) + 0.03
    hi_y = max(p["test"] for p in shown) + 0.03
    panels = (("plain", "(a) stratified dev", agreement["rho_plain"]),
              ("weighted", "(b) reweighted dev", agreement["rho_weighted"]))
    dash = (0, (3, 2))
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True)
        for ax, (key, title, rho) in zip(axes, panels):
            if reference is not None:
                ref_x, ref_y = (reference[0] if key == "plain" else reference[1]), reference[2]
                ax.fill_between([lo, ref_x], ref_y, hi_y, color=LIGHT, alpha=0.45, lw=0, zorder=0)
                ax.axhline(ref_y, color=BASELINE, lw=0.6, ls=dash, zorder=1)
                ax.axvline(ref_x, color=BASELINE, lw=0.6, ls=dash, zorder=1)
            for kind in ("seed", "baseline", "evolved"):
                sel = [p for p in shown if p["kind"] == kind]
                ax.scatter([p[key] for p in sel], [p["test"] for p in sel], s=13, color=KIND[kind]["color"],
                           marker=KIND[kind]["marker"], edgecolors="white", linewidths=0.4, zorder=3)
            ax.text(0.96, 0.05, rf"$\rho = {rho:.2f}$", transform=ax.transAxes, ha="right", va="bottom")
            ax.set_xlim(lo, hi_x)
            ax.set_ylim(lo, hi_y)
            ax.set_title(title)
            ax.set_xlabel("Dev fitness")
        if reference is not None:
            axes[0].text(lo + 0.01, hi_y - 0.01, "better on test,\nrejected on dev", ha="left", va="top", fontsize=6,
                         color=GREY)
        axes[0].set_ylabel("Test fitness")
        handles = [Line2D([], [], ls="none", marker=KIND[k]["marker"], color=KIND[k]["color"], ms=4, label=KIND[k]["label"])
                   for k in ("evolved", "baseline", "seed")]
        handles.append(Line2D([], [], color=BASELINE, lw=0.6, ls=dash, label="Llama Guard 3"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, columnspacing=0.9,
                   handletextpad=0.2)
        fig.tight_layout(w_pad=0.6)
        save(fig, base)
