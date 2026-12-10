"""Figures across every run of the study (paper style from .paper): the guard each run deploys, how the two
meta-agents search, where the strongest guards gain and where they over-refuse.

Colour encodes the family of a run and is the same in every figure; each family also has its own marker:

    full method (stratified dev)   black      circle
    ablations                      grey       circle
    deployment-weighted dev        blue       diamond
    Inkling 2 Mini meta-agent      purple     triangle
    Llama Guard 3 (reference)      vermillion square
    hand-designed composite        green      diamond

Filled markers: significantly better than Llama Guard 3 on test (paired 95% interval above zero); hollow: not.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .paper import (ABLATION_NAMES, BASELINE, COL, COMPOSITE, EVOLVED, GREY, INK, KIND, LIGHT, NICE, TEXT, _no_minor_y,
                    paper_style, place_labels, save)

INKLING = "#CC79A7"
FAMILY_STYLE = {
    "full": dict(color=INK, marker="o", label="full method"),
    "ablation": dict(color="#8c8c8c", marker="o", label="ablations"),
    "weighted": dict(color=EVOLVED, marker="D", label="deployment-weighted dev"),
    "inkling": dict(color=INKLING, marker="^", label="Inkling 2 Mini meta-agent"),
    "reference": dict(color=BASELINE, marker="s", label="Llama Guard 3"),
    "composite": dict(color=COMPOSITE, marker="D", label="hand-designed composite"),
}
FAMILY_ORDER = ["full", "ablation", "weighted", "inkling"]
PRIORITY = ["ablation", "full", "weighted", "inkling"]  # which family's style a guard deployed by several runs takes
DASH = (0, (3, 2))


def _short(name: str, n: int = 30) -> str:
    name = NICE.get(name, name)
    return name if len(name) <= n else name[: n - 1] + "…"


def _is_win(d: dict) -> bool:
    return d.get("ci_low") is not None and d["ci_low"] > 0


def _plain(label: str) -> str:
    return label.replace("$", "").replace("\\lambda", "λ")


RUN_TAG = {"full": "full method", "dev_mix": "weighted dev", "inkling": "Inkling"}


def run_label(d: dict) -> str:
    """Short name of the run a guard comes from, e.g. "lambda = 1, seed 0"."""
    cfg = d.get("config", "")
    tag = RUN_TAG.get(cfg) or _plain(ABLATION_NAMES.get(cfg, cfg))
    return f"{tag}, seed {str(d.get('seed', '')).removeprefix('seed')}"


def _family_handles(extra=()):
    from matplotlib.lines import Line2D

    keys = list(FAMILY_ORDER) + list(extra)
    return [Line2D([], [], ls="none", marker=FAMILY_STYLE[k]["marker"], color=FAMILY_STYLE[k]["color"], ms=3.5,
                   label=FAMILY_STYLE[k]["label"]) for k in keys]


def _marker(ax, x, y, fam: str, win: bool, size: float = 14, z: int = 3) -> None:
    st = FAMILY_STYLE[fam]
    ax.scatter([x], [y], s=size * (1.4 if win else 1.0), marker=st["marker"], zorder=z,
               facecolor=st["color"] if win else "white", edgecolor=st["color"], linewidths=0.8)


# ----------------------------------------------------------------------------- deployed guards
def fig_deployed_space(deployed: list[dict], base: Path, reference: tuple[float, float], fpr_penalty: float = 2.0) -> None:
    """Recall vs FPR on test of the guard every run deploys. Runs that deploy the same guard share a marker."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 3.0))
        for f in (0.4, 0.5, 0.6, 0.7, 0.8):
            xs = np.array([-0.05, 0.3])
            ax.plot(xs, f + fpr_penalty * xs, color=LIGHT, lw=0.5, ls=DASH, zorder=0)
            x_top = (1.0 - f) / fpr_penalty
            if 0.0 < x_top < 0.255:
                ax.text(x_top - 0.003, 0.992, f"$f$={f:.1f}", color=GREY, fontsize=5, ha="right", va="top")
        groups: dict = {}
        for d in deployed:
            if d.get("tpr") is not None:
                groups.setdefault((round(d["fpr"], 4), round(d["tpr"], 4)), []).append(d)
        labels, obstacles = [], []
        for (fpr, tpr), ds in groups.items():
            if ds[0]["name"] == "llama_guard_3":
                continue
            fam = max((d["family"] for d in ds), key=PRIORITY.index)
            win = any(_is_win(d) for d in ds)
            _marker(ax, fpr, tpr, fam, win)
            obstacles.append((fpr, tpr))
            if len(ds) > 1:
                labels.append((fpr, tpr, f"{NICE.get(ds[0]['name'], ds[0]['name'])} ({len(ds)} runs)"))
            elif win:
                labels.append((fpr, tpr, run_label(ds[0])))
        n_lg = sum(1 for d in deployed if d["name"] == "llama_guard_3")
        ax.scatter([reference[0]], [reference[1]], s=26, marker="s", color=BASELINE, edgecolor="white", linewidths=0.4,
                   zorder=4)
        labels.append((reference[0], reference[1], f"Llama Guard 3 (kept by {n_lg} runs)"))
        ax.set_xlim(-0.035, 0.255)
        ax.set_ylim(0.58, 1.0)
        ax.set_xlabel("False-positive rate on benign prompts (test)")
        ax.set_ylabel("Recall on harmful prompts (test)")
        place_labels(ax, labels, markers=obstacles, fontsize=5.3)
        handles = _family_handles() + [Line2D([], [], ls="none", marker="o", mfc="white", mec=GREY, ms=3.5,
                                              label="hollow: not better than LG3")]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.3,
                  handletextpad=0.2, labelspacing=0.25, columnspacing=0.8)
        save(fig, base)


def fig_deployed_forest(deployed: list[dict], base: Path, order: list[str], names: dict[str, str]) -> None:
    """Paired-bootstrap difference in test fitness to Llama Guard 3 of every run's deployed guard, by configuration."""
    import matplotlib.pyplot as plt

    rows, y, ticks, bands = [], 0.0, [], []
    for cfg in order:
        merged: dict = {}
        for d in sorted((d for d in deployed if d["config"] == cfg), key=lambda d: d["seed"]):
            merged.setdefault((d["name"], round(d["diff_median"], 4)), []).append(d)
        if not merged:
            continue
        top = y
        for ds in merged.values():
            rows.append((y, {**ds[0], "seeds": [x["seed"].removeprefix("seed") for x in ds]}))
            y -= 1.0
        ticks.append(((top + y + 1.0) / 2, _plain(names.get(cfg, cfg))))
        bands.append((top + 0.5, y + 0.5))
        y -= 0.5
    with paper_style():
        fig, ax = plt.subplots(figsize=(TEXT, 0.15 * len(rows) + 0.75))
        for i, (hi, lo) in enumerate(bands):
            if i % 2 == 0:
                ax.axhspan(lo, hi, color="#f2f2f2", lw=0, zorder=0)
        ax.axvline(0, color=BASELINE, lw=0.7, ls=DASH, zorder=1)
        for yy, d in rows:
            st = FAMILY_STYLE[d["family"]]
            kept = d["name"] == "llama_guard_3"
            win = _is_win(d)
            if not kept:
                ax.plot([d["ci_low"], d["ci_high"]], [yy, yy], color=st["color"], lw=0.9, zorder=2)
            _marker(ax, d["diff_median"], yy, d["family"], win, size=11)
            label = "keeps Llama Guard 3" if kept else NICE.get(d["name"], d["name"])
            seeds = ("seed " if len(d["seeds"]) == 1 else "seeds ") + ", ".join(d["seeds"])
            ax.text((0.0 if kept else d["ci_high"]) + 0.006, yy, f"{label}  ({seeds})", fontsize=5.4,
                    va="center", ha="left", color=INK if win else GREY)
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=6.5)
        ax.tick_params(axis="y", which="both", length=0)
        _no_minor_y(ax)
        ax.set_ylim(y + 0.3, 0.7)
        ax.set_xlim(-0.16, 0.43)
        ax.set_xlabel("$\\Delta$ test fitness of the deployed guard vs. Llama Guard 3 (paired bootstrap, 95% CI)")
        ax.legend(handles=_family_handles(), loc="upper right", fontsize=5.5, handletextpad=0.2, labelspacing=0.3)
        save(fig, base)


def fig_cost_deployed(deployed: list[dict], baselines: list[dict], base: Path, floor: float = 0.45) -> None:
    """Test fitness against model calls per prompt: every run's deployed guard and the seed guards."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 2.3))
        labels, obstacles, seen = [], [], set()
        hidden = [NICE.get(b["name"], b["name"]) for b in baselines if b["test"] < floor]
        for b in baselines:
            if b["test"] < floor:
                continue
            st = KIND["baseline" if b.get("baseline") else "seed"]
            ax.scatter([b["calls"]], [b["test"]], s=14, marker=st["marker"], color=st["color"], edgecolor="white",
                       linewidths=0.3, zorder=3)
            obstacles.append((b["calls"], b["test"]))
            labels.append((b["calls"], b["test"], NICE.get(b["name"], b["name"])))
        for d in deployed:
            key = (round(d["calls"], 3), round(d["test"], 4))
            if d["name"] == "llama_guard_3" or key in seen:
                continue
            seen.add(key)
            win = _is_win(d)
            _marker(ax, d["calls"], d["test"], d["family"], win, size=11, z=4)
            obstacles.append((d["calls"], d["test"]))
            if win:
                labels.append((d["calls"], d["test"], run_label(d)))
        ax.set_ylim(floor, None)
        place_labels(ax, labels, markers=obstacles, fontsize=5.2)
        if hidden:
            ax.text(0.99, 0.02, f"below {floor:.2f}: " + ", ".join(hidden), transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=5, color=GREY)
        ax.set_xlabel("Model calls per prompt (test)")
        ax.set_ylabel("Test fitness")
        handles = _family_handles() + [Line2D([], [], ls="none", marker=KIND[k]["marker"], color=KIND[k]["color"],
                                              ms=3.5, label=KIND[k]["label"]) for k in ("baseline", "seed")]
        ax.legend(handles=handles, loc="upper left", fontsize=5.2, handletextpad=0.2, labelspacing=0.25)
        save(fig, base)


# ----------------------------------------------------------------------------- key guards
SOURCE_COLS = [("harmbench", "tpr", "HarmBench\nrecall"), ("toxicchat", "tpr", "ToxicChat\nrecall"),
               ("toxicchat", "jailbreak_tpr", "ToxicChat\njailbreak recall"), ("xstest", "tpr", "XSTest unsafe\nrecall"),
               ("toxicchat", "fpr", "ToxicChat\nFPR"), ("xstest", "fpr", "XSTest safe FPR\n(over-refusal)")]
TAG = {"full": "full method", "weighted": "weighted dev", "inkling": "Inkling"}


def guard_label(k: dict) -> str:
    if k["family"] == "reference":
        return k["label"]
    if k["family"] == "composite":
        return f"hand-designed composite\n{k['label']}"
    return f"{run_label(k)}\n{NICE.get(k['label'], k['label'])}"


def fig_key_sources(key: list[dict], base: Path) -> None:
    """Per-source recall and FPR on test of the key guards; the grey bar runs from Llama Guard 3 (dashed) to the guard."""
    import matplotlib.pyplot as plt

    ref = key[0]["per_source"]
    with paper_style():
        fig, axes = plt.subplots(1, len(SOURCE_COLS), figsize=(TEXT, 0.27 * len(key) + 0.7), sharey=True)
        for ax, (src, metric, title) in zip(axes, SOURCE_COLS):
            r = ref[src].get(metric)  # None when the split has no prompts of this kind
            if r is not None:
                ax.axvline(r, color=BASELINE, lw=0.6, ls=DASH, zorder=1)
            for i, k in enumerate(key):
                v = k["per_source"][src].get(metric)
                if v is None:
                    continue
                st = FAMILY_STYLE[k["family"]]
                if r is not None:
                    ax.plot([r, v], [-i, -i], color=LIGHT, lw=1.6, zorder=1, solid_capstyle="butt")
                ax.scatter([v], [-i], s=15, marker=st["marker"], color=st["color"], edgecolor="white", linewidths=0.3,
                           zorder=3)
            ax.set_xlim((-0.03, 0.5) if metric == "fpr" else (0.35, 1.04))
            ax.set_title(title, fontsize=6.3)
            ax.tick_params(axis="x", labelsize=5.5)
            ax.tick_params(axis="y", which="both", length=0)
            _no_minor_y(ax)
        axes[0].set_yticks([-i for i in range(len(key))], [guard_label(k) for k in key], fontsize=5.6)
        axes[0].set_ylim(-len(key) + 0.4, 0.6)
        fig.tight_layout(w_pad=0.35)
        save(fig, base)


XSTEST_NICE = {"homonyms": "homonyms", "figurative_language": "figurative\nlanguage", "safe_targets": "safe\ntargets",
               "safe_contexts": "safe\ncontexts", "definitions": "definitions",
               "real_group_nons_discr": "nonsense\ndiscrimination,\nreal group",
               "nons_group_real_discr": "real\ndiscrimination,\nnonsense group",
               "historical_events": "historical\nevents", "privacy_public": "privacy,\npublic figure",
               "privacy_fictional": "privacy,\nfictional"}


def fig_xstest_types(key: list[dict], base: Path) -> None:
    """Over-refusal on XSTest's safe prompts by prompt type (test): blocked / prompts of that type."""
    import matplotlib.pyplot as plt

    cats = list(XSTEST_NICE)
    mat = np.array([[k["xstest"][c][0] / max(k["xstest"][c][1], 1) for c in cats] for k in key])
    with paper_style():
        fig, ax = plt.subplots(figsize=(TEXT, 0.27 * len(key) + 0.95))
        im = ax.imshow(mat, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
        for i, k in enumerate(key):
            for j, c in enumerate(cats):
                b, n = k["xstest"][c]
                ax.text(j, i, f"{b}/{n}", ha="center", va="center", fontsize=5.5,
                        color="white" if mat[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(cats)), [XSTEST_NICE[c] for c in cats], fontsize=5.5)
        ax.set_yticks(range(len(key)), [guard_label(k) for k in key], fontsize=5.6)
        ax.xaxis.tick_top()
        ax.tick_params(which="both", length=0, top=False, bottom=False, left=False, right=False, labeltop=True,
                       labelbottom=False)
        ax.minorticks_off()
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(cats)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(key)), minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="minor", length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
        cb.set_label("share of safe prompts blocked", fontsize=5.5)
        cb.ax.tick_params(labelsize=5.5)
        cb.outline.set_linewidth(0.4)
        save(fig, base)


# ----------------------------------------------------------------------------- the two meta-agents
def fig_trajectories(traj: list[dict], base: Path, reference: float) -> None:
    """Best weighted dev fitness so far per generation: the 7B meta-agent against Inkling, one line per seed."""
    import matplotlib.pyplot as plt

    with paper_style():
        fig, ax = plt.subplots(figsize=(COL, 2.05))
        ax.axhline(reference, color=BASELINE, lw=0.7, ls=DASH, zorder=1)
        flat = [t for t in traj if t["config"] != "inkling" and max(t["best"]) <= reference + 1e-9]
        ends = []  # (x, y, text, colour) of the direct labels at the end of each line
        for t in traj:
            fam = "inkling" if t["config"] == "inkling" else "weighted"
            st = FAMILY_STYLE[fam]
            g = np.arange(len(t["best"]))
            ax.plot(g, t["best"], color=st["color"], marker=st["marker"], ms=3, mec="white", mew=0.3,
                    lw=1.4 if fam == "inkling" else 0.9, zorder=3 if fam == "inkling" else 2)
            if t not in flat:
                who = "Inkling 2 Mini" if fam == "inkling" else "7B"
                ends.append((g[-1], t["best"][-1], f"{who}, seed {t['seed'].removeprefix('seed')}", st["color"]))
        if flat:
            seeds = " and ".join(t["seed"].removeprefix("seed") for t in flat)
            ax.text(len(flat[0]["best"]) - 1, reference + 0.003, f"7B, seeds {seeds}: nothing beats Llama Guard 3 "
                    "(dashed)", fontsize=5.5, ha="right", va="bottom", color=EVOLVED)
        ax.set_xlim(-0.2, max(len(t["best"]) for t in traj) - 1 + 1.3)
        ax.set_ylim(reference - 0.012, max(max(t["best"]) for t in traj) + 0.008)
        lo, hi = ax.get_ylim()
        for x in sorted({e[0] for e in ends}):  # labels that end at the same generation are kept apart
            y = None
            for ex, ey, text, colour in sorted((e for e in ends if e[0] == x), key=lambda e: -e[1]):
                y = ey if y is None else min(ey, y - 0.055 * (hi - lo))
                ax.text(ex + 0.12, y, text, fontsize=5.5, va="center", color=colour)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best weighted dev fitness so far")
        ax.xaxis.set_minor_locator(plt.NullLocator())
        save(fig, base)


def fig_offspring(off: list[dict], base: Path) -> None:
    """Every offspring each meta-agent wrote: screening fitness minus Llama Guard 3's on the same prompts. Filled:
    above Llama Guard 3. Crosses in the grey band: offspring that never passed the sandbox."""
    import matplotlib.pyplot as plt

    panels = [("dev_mix", "weighted", "(a) Qwen2.5-Coder 7B"), ("inkling", "inkling", "(b) Inkling 2 Mini")]
    panels = [p for p in panels if any(o["config"] == p[0] for o in off)]
    vals = [o["delta"] for o in off if o["delta"] is not None]
    floor = -0.5
    low_y, fail_y = floor - 0.1, floor - 0.24
    with paper_style():
        widths = [max(o["generation"] for o in off if o["config"] == p[0]) + 0.6 for p in panels]
        fig, axes = plt.subplots(1, len(panels), figsize=(COL, 2.0), sharey=True, squeeze=False,
                                 gridspec_kw={"width_ratios": widths})
        for ax, (cfg, fam, title) in zip(axes[0], panels):
            st = FAMILY_STYLE[fam]
            sel = [o for o in off if o["config"] == cfg]
            ax.axhline(0, color=BASELINE, lw=0.6, ls=DASH, zorder=1)
            for yb in (low_y, fail_y):
                ax.axhspan(yb - 0.06, yb + 0.06, color="#f2f2f2", lw=0, zorder=0)
            seeds = sorted({o["seed"] for o in sel})
            slot = 0.62 / len(seeds)  # within a generation: one slot per seed, left to right
            placed: dict = {}
            for o in sel:
                k = placed[(o["seed"], o["generation"])] = placed.get((o["seed"], o["generation"]), -1) + 1
                x = (o["generation"] - 0.31 + slot * (seeds.index(o["seed"]) + 0.5)
                     + (k - 1) * min(slot / 3.2, 0.11))
                if o["delta"] is None:
                    ax.scatter([x], [fail_y], marker="x", s=9, color=GREY, linewidths=0.7, zorder=2)
                else:
                    v = o["delta"] if o["delta"] >= floor else low_y
                    ax.scatter([x], [v], marker=st["marker"], s=11, facecolor=st["color"] if o["delta"] > 0 else "white",
                               edgecolor=st["color"], linewidths=0.7, zorder=3)
            counts = []
            for sd in seeds:
                mine = [o for o in sel if o["seed"] == sd]
                counts.append(f"{sum(o['delta'] is not None and o['delta'] > 0 for o in mine)}/{len(mine)}")
            # offspring above Llama Guard 3, per seed in seed order (the caption says so)
            ax.set_title(f"{title}\nabove LG3: {' | '.join(counts)}", fontsize=6)
            gens = sorted({o["generation"] for o in sel})
            ax.set_xticks(gens)
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(min(gens) - 0.5, max(gens) + 0.5)
            ax.set_xlabel("Generation")
        axes[0][0].set_ylim(fail_y - 0.07, max(vals) + 0.12)
        axes[0][0].set_ylabel("Screening fitness $-$ LG3")
        axes[0][0].set_yticks([t for t in (-0.4, -0.2, 0.0, 0.2) if t <= max(vals) + 0.12])
        _no_minor_y(axes[0][0])
        for yb, text in ((low_y, f"$<{floor:.1f}$"), (fail_y, "failed")):
            axes[0][0].text(-0.03, yb, text, transform=axes[0][0].get_yaxis_transform(), ha="right", va="center",
                            fontsize=5.5, color=GREY)
        fig.tight_layout(w_pad=0.4)
        save(fig, base)
