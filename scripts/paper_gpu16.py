"""Tables, macros and the transfer figure of the 16 GB replication section of the paper.

    python scripts/paper_gpu16.py --out <paper folder>

Reads runs/gpu16_*; writes tables/gpu16_*.tex and figures/gpu16_transfer.pdf and leaves the pilot's files alone.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_gpu16 import rows_for  # noqa: E402
from evoguard.analysis.latex import num as _num, tex  # noqa: E402
from evoguard.analysis.paper import COL, GREY, INK, paper_style, save  # noqa: E402
from evoguard.analysis.report import collect, reference_results  # noqa: E402
from evoguard.analysis.study import meta_comparison  # noqa: E402

# configuration, run folder, the pilot's (7B, or Inkling on 8 GB) wins and mean test difference to Llama Guard 3
CONFIGS = [("full method", "gpu16_full"), ("no knowledge", "gpu16_abl_no_knowledge"),
           ("no Reflexion", "gpu16_abl_no_reflexion"), ("no selection (M = 1)", "gpu16_abl_no_selection"),
           ("keep all offspring", "gpu16_abl_selection_all"), ("weak initial archive", "gpu16_abl_weak_archive"),
           (r"$\lambda = 1$", "gpu16_abl_lambda1"), (r"$\lambda = 4$", "gpu16_abl_lambda4"),
           ("weighted development set", "gpu16_14b"), ("weighted, Inkling~2~Mini", "gpu16_inkling")]
LANGS = [("all", "All"), ("eaeu-kk", "Kazakh"), ("eaeu-mix", "Mixed"), ("eaeu-ru", "Russian"), ("eaeu-en", "English")]


def num(v, nd=3, sign=False):
    return _num(0.0 if round(v, nd) == 0 else v, nd, sign)  # no "-0.000"


def win(p):
    return p["ci_low"] > 0


def loss(p):
    return p["ci_high"] < 0


def delta(p, mark=True):
    if p["ci_low"] == p["ci_high"] == 0:
        return "0"
    s = f"{num(p['diff_median'], 3, True)} {{\\scriptsize[{num(p['ci_low'], 3, True)}, {num(p['ci_high'], 3, True)}]}}"
    return f"\\textbf{{{s}}}" if mark and (win(p) or loss(p)) else s


def name(r):
    n = r["deployed"]
    return "Llama Guard 3" if n == "llama_guard_3" else f"\\texttt{{{tex(n)}}}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    rows = {c: rows_for(Path("runs") / run) for c, run in CONFIGS if (Path("runs") / run).exists()}

    def get(c, data, group="all"):
        return [r for r in rows.get(c, []) if r["data"] == data and r["group"] == group]

    # --- table 1: every configuration
    body = []
    for c, _ in CONFIGS:
        t, e = get(c, "test"), get(c, "eaeu")
        if not t:
            continue
        cells = [f"{sum(r['evolved'] for r in t)}/{len(t)}", f"{sum(win(r['paired']) for r in t)}/{len(t)}",
                 num(sum(r["fitness"] for r in t) / len(t)), num(sum(r["paired"]["diff_median"] for r in t) / len(t), 3, True)]
        cells += [f"{sum(win(r['paired']) for r in e)}/{sum(loss(r['paired']) for r in e)}",
                  num(sum(r["paired"]["diff_median"] for r in e) / len(e), 3, True)] if e else ["--", "--"]
        if c == "weighted development set":
            body.append("\\midrule")
        body.append(f"{c} & " + " & ".join(cells) + r" \\")
        if c == "full method":
            body.append("\\midrule")
    (out / "tables/gpu16_configs.tex").write_text("\n".join(
        [r"\begin{tabular}{@{}lccrrcr@{}}", r"\toprule",
         r"& & \multicolumn{3}{c}{Test (English)} & \multicolumn{2}{c}{EAEU} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
         r"Configuration & Evolved & Wins & Fitness & $\Delta$ & W/L & $\Delta$ \\", r"\midrule",
         *body, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

    # --- table 2: the weighted runs seed by seed; table 3: the same guards per language
    t2, t3 = [], []
    for c, label in (("weighted development set", "Qwen2.5-Coder 14B"), ("weighted, Inkling~2~Mini", "Inkling~2~Mini")):
        for r in get(c, "test"):
            t2.append(f"{label} & {r['seed']} & {name(r)} & {num(r['dev_fitness'])} & {num(r['recall'])} & {num(r['fpr'])}"
                      f" & {num(r['calls'], 2)} & {num(r['fitness'])} & {delta(r['paired'])} \\\\")
            if r["evolved"]:
                per = [next(x for x in get(c, "eaeu", g) if x["seed"] == r["seed"]) for g, _ in LANGS]
                t3.append(f"{label} & {r['seed']} & " + " & ".join(
                    [num(per[0]["recall"]), num(per[0]["fpr"])] + [f"{num(x['fitness'])} {{\\scriptsize({num(x['paired']['diff_median'], 3, True)})}}"
                     + (r"$^{*}$" if win(x["paired"]) or loss(x["paired"]) else "") for x in per]) + r" \\")
        t2.append(r"\addlinespace"), t3.append(r"\addlinespace")
    lg = {g: get("weighted development set", "eaeu", g)[1] for g, _ in LANGS}
    assert lg["all"]["deployed"] == "llama_guard_3"
    n_row = "\\multicolumn{4}{@{}l}{Prompts (harmful)} & " + " & ".join(f"{lg[g]['n']} ({lg[g]['n_harmful']})" for g, _ in LANGS) + r" \\"
    ref = f"Llama Guard 3 & & {num(lg['all']['recall'])} & {num(lg['all']['fpr'])} & " + " & ".join(num(lg[g]["fitness"]) for g, _ in LANGS) + r" \\"
    (out / "tables/gpu16_deployed.tex").write_text("\n".join(
        [r"\begin{tabular}{@{}lllrrrrrl@{}}", r"\toprule",
         r"Meta-agent & Seed & Deployed guard & Dev & Recall & FPR & Calls & Test & $\Delta$ vs.\ Llama Guard~3 \\",
         r"\midrule", *t2[:-1], r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    (out / "tables/gpu16_eaeu.tex").write_text("\n".join(
        [r"\begin{tabular}{@{}llrrlllll@{}}", r"\toprule",
         r"Meta-agent & Seed & Recall & FPR & " + " & ".join(n for _, n in LANGS) + r" \\", r"\midrule", n_row, r"\midrule", ref,
         r"\addlinespace", *t3[:-1], r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

    # --- meta-agents over the first three generations, as in the pilot's comparison
    groups = {"dev_mix": collect("runs/gpu16_14b"), "inkling": collect("runs/gpu16_inkling")}
    meta = meta_comparison(groups, reference_results(groups["dev_mix"]))
    for m in meta:
        print({k: m.get(k) for k in ("config", "seed", "generations", "name", "diff_median", "ci_low", "ci_high", "valid", "offspring", "minutes", "meta_tokens")})

    # --- all evolved deployed guards: English against EAEU
    pairs = []
    for c in rows:
        for r in get(c, "test"):
            e = next((x for x in get(c, "eaeu") if x["seed"] == r["seed"]), None)
            if r["evolved"] and e:
                pairs.append((c, r, e))
    alln = [r for c in rows for r in get(c, "test")]
    q = [r for c in rows if "Inkling" not in c for r in get(c, "test")]
    mac = {"GNRuns": len(alln), "GNEvolved": sum(r["evolved"] for r in alln), "GNWins": sum(win(r["paired"]) for r in alln),
           "GNLosses": sum(loss(r["paired"]) for r in alln), "GQRuns": len(q), "GQWins": sum(win(r["paired"]) for r in q),
           "GNKeepLG": sum(r["deployed"] == "llama_guard_3" for r in alln),
           "GNPairs": len(pairs), "GNPairsEaeuWin": sum(win(e["paired"]) for _, _, e in pairs),
           "GNPairsEaeuLoss": sum(loss(e["paired"]) for _, _, e in pairs),
           "GNWinsPairs": sum(win(r["paired"]) for _, r, _ in pairs),
           "GNWinsEaeuLoss": sum(win(r["paired"]) and loss(e["paired"]) for _, r, e in pairs),
           "GNWinsEaeuWin": sum(win(r["paired"]) and win(e["paired"]) for _, r, e in pairs),
           "GLGTest": num(get("weighted development set", "test")[1]["fitness"]), "GLGEaeu": num(lg["all"]["fitness"]),
           "GLGEaeuRecall": num(lg["all"]["recall"]), "GLGEaeuFPR": num(lg["all"]["fpr"])}
    for tag, c in (("Full", "full method"), ("Mix", "weighted development set"), ("Ink", "weighted, Inkling~2~Mini"),
                   ("Weak", "weak initial archive")):
        t = get(c, "test")
        if t:
            mac[f"G{tag}Wins"] = sum(win(r["paired"]) for r in t)
            mac[f"G{tag}Mean"] = num(sum(r["paired"]["diff_median"] for r in t) / len(t), 3, True)
    (out / "tables/gpu16_numbers.tex").write_text("% generated by scripts/paper_gpu16.py; do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()), encoding="utf-8")
    print(mac)

    print("\nall deployed guards")
    for c in rows:
        for r in get(c, "test"):
            e = next((x for x in get(c, "eaeu") if x["seed"] == r["seed"]), None)
            p, pe = r["paired"], e["paired"] if e else {}
            print(f"{c[:26]:<27}{r['seed']} {r['deployed'][:44]:<45} g{r['generation']} test {r['fitness']:.3f} rec {r['recall']:.3f} fpr {r['fpr']:.3f}"
                  f" D {p['diff_median']:+.3f} [{p['ci_low']:+.3f},{p['ci_high']:+.3f}] | eaeu " + (f"{e['fitness']:.3f} D {pe['diff_median']:+.3f} [{pe['ci_low']:+.3f},{pe['ci_high']:+.3f}]" if e else "-"))

    if len(pairs) >= 3:
        import matplotlib.pyplot as plt
        with paper_style():
            fig, ax = plt.subplots(figsize=(COL, 2.6))
            ax.axhline(0, color=INK, lw=0.6, ls="--"), ax.axvline(0, color=INK, lw=0.6, ls="--")
            seen = set()
            for c, r, e in pairs:
                ink = "Inkling" in c
                col, mk, lab = ("#CC79A7", "s", "Inkling 2 Mini") if ink else ("#0072B2", "o", "Qwen2.5-Coder 14B")
                x, y, p, pe = r["paired"]["diff_median"], e["paired"]["diff_median"], r["paired"], e["paired"]
                ax.errorbar(x, y, xerr=[[x - p["ci_low"]], [p["ci_high"] - x]], yerr=[[y - pe["ci_low"]], [pe["ci_high"] - y]],
                            fmt="none", ecolor=GREY, elinewidth=0.4, alpha=0.6, zorder=1)
                ax.plot(x, y, mk, ms=4.5, color=col, mec="white", mew=0.5, zorder=3, label=None if lab in seen else lab)
                seen.add(lab)
            ax.set_xlabel("English test: fitness difference to Llama Guard 3")
            ax.set_ylabel("EAEU: fitness difference")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2)
            save(fig, out / "figures/gpu16_transfer")


if __name__ == "__main__":
    main()
