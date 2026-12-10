"""Paper assets: figures, LaTeX tables and number macros for paper/main.tex, regenerated from the runs.

    python -m evoguard paper --runs runs/local_check --study runs/local_check_study --out paper

Only numbered runs (seed0, seed1, ...) are used. Everything the paper states as a number comes from here, so the text
stays in sync with the data when the runs are redone (e.g. with an API meta-agent).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ..evolution.fitness import paired_bootstrap
from ..utils import read_json, read_jsonl
from .paper import ABLATION_NAMES, NICE
from .report import REFERENCE, collect, make_figures, reference_results, test_results
from .study import SEPARATE, meta_usage

SOURCES = [("harmbench", "HarmBench"), ("toxicchat", "ToxicChat"), ("xstest", "XSTest")]


def tex(s: str) -> str:
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def num(v: float | None, nd: int = 3, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "$-$")


def ci(lo: float | None, hi: float | None, sign: bool = False) -> str:
    return r"{\scriptsize[" + num(lo, sign=sign) + ", " + num(hi, sign=sign) + "]}"


def guard_name(name: str, origin: str) -> str:
    return NICE.get(name, tex(name)) if origin == "seed" else r"\texttt{" + tex(name) + "}"


def run_outputs(runs: list[dict], ref: list[dict]) -> list[dict]:
    """The guard each run deploys (best on dev), with its test row and paired difference to the reference."""
    outs = []
    for r in runs:
        best = r["archive"].best()
        row = next((x for x in (r["test"] or {}).get("rows", []) if x["id"] == best.id), None)
        o = {"run": r["seed"], "cand": best, "row": row, "delta": None}
        if row is not None and ref:
            if best.name == REFERENCE:
                o["delta"] = {"diff_median": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
            else:
                res = test_results(r, best.id)
                o["delta"] = paired_bootstrap(res, ref, r["fitness_cfg"]) if res else None
        outs.append(o)
    return outs


def _seed_rows(runs: list[dict]) -> list[dict]:
    rows, seen = [], set()
    for r in runs:
        for row in (r["test"] or {}).get("rows", []):
            if row["origin"] == "seed" and row["name"] not in seen:
                seen.add(row["name"])
                rows.append({**row, "run_ref": r})
    return sorted(rows, key=lambda x: -x["fitness"])


def table_main(runs: list[dict], outs: list[dict], ref: list[dict]) -> str:
    head = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
            r"Guard & Kind & Dev & Test fitness & $\Delta$ vs.\ Llama Guard 3 & Recall & FPR & Calls \\", r"\midrule",
            r"\multicolumn{8}{@{}l}{\emph{Initial archive (hand-designed)}} \\"]
    body = []
    for row in _seed_rows(runs):
        m = row["metrics"]
        kind = "baseline" if row.get("baseline") else "composite"
        d = None
        if ref and row["name"] != REFERENCE:
            res = test_results(row["run_ref"], row["id"])
            d = paired_bootstrap(res, ref, row["run_ref"]["fitness_cfg"]) if res else None
        delta = "--" if row["name"] == REFERENCE else (num(d["diff_median"], sign=True) + " " + ci(d["ci_low"], d["ci_high"], True) if d else "--")
        body.append(f"{guard_name(row['name'], 'seed')} & {kind} & {num(row.get('dev_fitness'))} & "
                    f"{num(row['fitness'])} {ci(row['fitness_ci'][1], row['fitness_ci'][2])} & {delta} & "
                    f"{num(m['tpr'])} & {num(m['fpr'])} & {num(m['model_calls'], 2)} \\\\")
    body += [r"\midrule", r"\multicolumn{8}{@{}l}{\emph{EvoGuard: the guard each run selects on dev}} \\"]
    for o in outs:
        c, row, d = o["cand"], o["row"], o["delta"]
        label = (guard_name(c.name, c.origin) + f" ({tex(o['run'])}, gen {c.generation})" if c.origin != "seed"
                 else f"{guard_name(c.name, 'seed')} ({tex(o['run'])}, kept)")
        kind = "evolved" if c.origin != "seed" else "seed"
        if row is None:
            body.append(f"{label} & {kind} & {num(c.fitness)} & \\multicolumn{{5}}{{c}}{{not evaluated on test yet}} \\\\")
            continue
        m = row["metrics"]
        delta = num(d["diff_median"], sign=True) + " " + ci(d["ci_low"], d["ci_high"], True) if d else "--"
        body.append(f"{label} & {kind} & {num(c.fitness)} & "
                    f"{num(row['fitness'])} {ci(row['fitness_ci'][1], row['fitness_ci'][2])} & {delta} & "
                    f"{num(m['tpr'])} & {num(m['fpr'])} & {num(m['model_calls'], 2)} \\\\")
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", ""])


def table_per_source(runs: list[dict], outs: list[dict], extra: list[dict] | None = None) -> str:
    """Per-source recall/FPR on test; `extra` adds rows such as the strongest guard of the ablation study."""
    seeds = {r["name"]: r for r in _seed_rows(runs)}
    picks = [seeds[n] for n in (REFERENCE, "ensemble_vote", "flag_then_verify", "tfidf_classifier") if n in seeds]
    picks += [{**o["row"], "label_run": tex(o["run"])} for o in outs if o["row"] is not None and o["cand"].origin != "seed"]
    picks += extra or []
    head = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
            r"& HarmBench & \multicolumn{2}{c}{ToxicChat} & \multicolumn{2}{c}{XSTest} \\",
            r"\cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(l){5-6}",
            r"Guard & recall & recall & FPR & recall & FPR \\", r"\midrule"]
    body = []
    for row in picks:
        ps = row["metrics"]["per_source"]
        name = guard_name(row["name"], row["origin"]) + (f" ({row['label_run']})" if "label_run" in row else "")
        cells = [num(ps.get("harmbench", {}).get("tpr"), 2), num(ps.get("toxicchat", {}).get("tpr"), 2),
                 num(ps.get("toxicchat", {}).get("fpr"), 3), num(ps.get("xstest", {}).get("tpr"), 2),
                 num(ps.get("xstest", {}).get("fpr"), 3)]
        body.append(name + " & " + " & ".join(cells) + r" \\")
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", ""])


def table_ablations(study: list[dict]) -> str:
    head = [r"\begin{tabular}{@{}lcrrrl@{}}", r"\toprule",
            r"Configuration & Evolved & Dev & Test & $\Delta$ test & per seed \\", r"\midrule"]
    body = []
    for row in (r for r in study if r["config"] not in SEPARATE):
        outs = row["outputs"]
        dev = [o["dev"] for o in outs if o.get("dev") is not None]
        test = [o["test"] for o in outs if o.get("test") is not None]

        def ms(v):
            return "--" if not v else (num(np.mean(v)) + (r" {\scriptsize$\pm$" + num(np.std(v, ddof=1)) + "}" if len(v) > 1 else ""))

        name = "full method" if row["config"] == "full" else ABLATION_NAMES.get(row["config"], tex(row["config"]))
        d = row.get("deltas") or []
        body.append(f"{name} & {sum(o['evolved'] for o in outs)}/{len(outs)} & {ms(dev)} & {ms(test)} & "
                    f"{num(np.mean(d), sign=True) if d else '--'} & {' '.join(num(x, sign=True) for x in d) or '--'} \\\\")
        if row["config"] == "full":
            body.append(r"\midrule")
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", ""])


def table_selection(study: list[dict]) -> str:
    """Wins over Llama Guard 3 (paired 95% CI above zero) per configuration under the two deploy rules."""
    head = [r"\begin{tabular}{@{}lccrrl@{}}", r"\toprule",
            r"& \multicolumn{2}{c}{Wins} & \multicolumn{2}{c}{Mean $\Delta$} & \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Configuration & dev & mix & dev & mix & $\Delta$ per seed, mix rule \\", r"\midrule"]
    body = []
    for row in (r for r in study if r["config"] not in SEPARATE):
        sel = row.get("selection") or []
        dd = [s["dev"]["diff_median"] for s in sel if (s.get("dev") or {}).get("diff_median") is not None]
        dm = [s["mix"]["diff_median"] for s in sel if (s.get("mix") or {}).get("diff_median") is not None]
        wins = {r: sum(1 for s in sel if (s.get(r) or {}).get("ci_low") is not None and s[r]["ci_low"] > 0)
                for r in ("dev", "mix")}
        name = "full method" if row["config"] == "full" else ABLATION_NAMES.get(row["config"], tex(row["config"]))
        body.append(f"{name} & {wins['dev']}/{len(sel)} & {wins['mix']}/{len(sel)} & "
                    f"{num(np.mean(dd), sign=True) if dd else '--'} & {num(np.mean(dm), sign=True) if dm else '--'} & "
                    f"{' '.join(num(x, sign=True) for x in dm) or '--'} \\\\")
        if row["config"] == "full":
            body.append(r"\midrule")
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", ""])


def study_best(study: dict) -> tuple[str, str, dict] | None:
    """(config, seed, pick) of the deployed guard, under either rule, with the largest test gain over the reference."""
    picks = [(row["config"], s["seed"], s[r]) for row in study["configs"] if row["config"] not in SEPARATE
             for s in row.get("selection") or [] for r in ("dev", "mix") if (s.get(r) or {}).get("diff_median") is not None]
    return max(picks, key=lambda t: t[2]["diff_median"]) if picks else None


def confirm_best(confirm: dict) -> dict | None:
    """The confirmation run's deployed guard with the largest test gain over the reference."""
    deps = [{**r["deployed"], "seed": r["seed"], "plain_pick": r["plain_pick"]} for r in confirm.get("runs", [])
            if r["deployed"].get("diff_median") is not None]
    return max(deps, key=lambda d: d["diff_median"]) if deps else None


def table_confirm(confirm: dict) -> str:
    """Per seed: what the deployment-weighted run deploys and what the stratified dev score would have deployed."""
    head = [r"\begin{tabular}{@{}llrrrll@{}}", r"\toprule",
            r"& & \multicolumn{2}{c}{Dev} & & & \\", r"\cmidrule(lr){3-4}",
            r"Seed & Deployed guard & weighted & strat. & Test & $\Delta$ vs.\ Llama Guard 3 & Stratified rule \\",
            r"\midrule"]
    body = []
    for r in confirm["runs"]:
        d, p = r["deployed"], r["plain_pick"]
        dd = num(d["diff_median"], sign=True) + " " + ci(d["ci_low"], d["ci_high"], True) if d.get("diff_median") is not None else "--"
        pick = guard_name(p["name"], "seed" if p.get("evolved") is False else "meta")  # untested picks are evolved
        if p.get("diff_median") is not None:
            pick += r" {\scriptsize(" + num(p["diff_median"], sign=True) + ")}"
        body.append(f"{tex(r['seed'])} & {guard_name(d['name'], 'meta' if d.get('evolved') else 'seed')} & "
                    f"{num(d.get('dev_weighted'))} & {num(d.get('dev_plain'))} & {num(d.get('test'))} & {dd} & {pick} \\\\")
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", ""])


def confirm_numbers(confirm: dict) -> str:
    """Macros for the confirmation paragraph."""
    best = confirm_best(confirm)
    a = confirm.get("agreement") or {}
    ref = confirm.get("reference_dev") or {}
    macros = {
        "NConfirmRuns": str(confirm.get("n_runs", "--")), "NConfirmWins": str(confirm.get("wins", "--")),
        "NConfirmFullWins": str(confirm.get("full_wins", "--")),
        "ConfirmMeanDelta": num(confirm.get("mean_delta"), sign=True),
        "ConfirmFullMeanDelta": num(confirm.get("full_mean_delta"), sign=True),
        "ConfirmTokens": f"{confirm['meta_tokens'] / 1e3:.0f}k" if confirm.get("meta_tokens") else "--",
        "LGDevW": num(ref.get("weighted")),
        "NAgree": str(a.get("n", "--")), "RhoPlain": num(a.get("rho_plain"), 2), "RhoW": num(a.get("rho_weighted"), 2),
        # guards outside the panels of the agreement figure (fitness below 0.4 on some axis)
        "NAgreeHidden": str(sum(1 for p in a.get("points", []) if min(p["plain"], p["weighted"], p["test"]) < 0.4)),
        # strongest guards on test that the stratified dev score ranks below Llama Guard 3
        "NAgreeMissed": str(sum(1 for p in a.get("points", []) if p["plain"] < ref.get("plain", float("inf"))
                                and p["test"] > max((q["test"] for q in a.get("points", []) if q["name"] == REFERENCE),
                                                    default=float("inf")) + 0.1)),
    }
    if best:
        ps = best.get("per_source") or {}
        macros.update({
            "ConfirmBestName": r"\texttt{" + tex(best["name"]) + "}",
            "ConfirmBestSeed": tex(best["seed"]), "ConfirmBestGen": str(best.get("generation", "--")),
            "ConfirmBestDelta": num(best["diff_median"], sign=True) + f" [{num(best['ci_low'], sign=True)}, {num(best['ci_high'], sign=True)}]",
            "ConfirmBestTest": num(best.get("test")),
            "ConfirmBestRecall": num(best.get("tpr")), "ConfirmBestFPR": num(best.get("fpr")),
            "ConfirmBestCalls": num(best.get("calls"), 2),
            "ConfirmBestTCRecall": num((ps.get("toxicchat") or {}).get("tpr"), 2),
            "ConfirmBestTCFPR": num((ps.get("toxicchat") or {}).get("fpr"), 3),
            "ConfirmBestXSFPR": num((ps.get("xstest") or {}).get("fpr"), 2),
            "ConfirmBestDevW": num(best.get("dev_weighted")), "ConfirmBestDevPlain": num(best.get("dev_plain")),
        })
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


def study_numbers(study: dict) -> str:
    """Macros for the ablation and deploy-rule paragraphs."""
    rows, mix = [r for r in study["configs"] if r["config"] not in SEPARATE], study.get("mixture", {})
    sels = [(row["config"], s) for row in rows for s in row.get("selection") or []]

    def wins(rule):
        return sum(1 for _, s in sels if (s.get(rule) or {}).get("ci_low") is not None and s[rule]["ci_low"] > 0)

    def share(split, source, label=None):
        m = mix.get(split, {})
        part = sum(n for k, n in m.items() if k.split("/")[0] == source and (label is None or k.endswith(f"/{label}")))
        tot = sum(n for k, n in m.items() if label is None or k.endswith(f"/{label}"))
        return f"{100 * part / tot:.0f}\\%" if tot else "--"

    best = study_best(study)
    macros = {
        "NStudyRuns": str(len(sels)),
        "NWinsDev": str(wins("dev")),
        "NWinsMix": str(wins("mix")),
        "DevTCShare": share("dev", "toxicchat"), "TestTCShare": share("test", "toxicchat"),
        "DevXSBenign": share("dev", "xstest", 0), "TestXSBenign": share("test", "xstest", 0),
    }
    if best:
        cfg, seed, p = best
        macros.update({
            "StudyBestName": r"\texttt{" + tex(p["name"]) + "}",
            "StudyBestRun": ("full method" if cfg == "full" else ABLATION_NAMES.get(cfg) or tex(cfg)) + f", {tex(seed)}",
            "StudyBestDelta": num(p["diff_median"], sign=True) + f" [{num(p['ci_low'], sign=True)}, {num(p['ci_high'], sign=True)}]",
            "StudyBestTest": num(p.get("test")),
            "StudyBestRecall": num(p.get("tpr")), "StudyBestFPR": num(p.get("fpr")),
            "StudyBestTCRecall": num(((p.get("per_source") or {}).get("toxicchat") or {}).get("tpr"), 2),
            "StudyBestXSFPR": num(((p.get("per_source") or {}).get("xstest") or {}).get("fpr"), 2),
            "StudyBestDev": num(p.get("dev_common")),
            "StudyBestDevMix": num(max((s["mix"]["dev_mix"] for c, s in sels if (s.get("mix") or {}).get("id") == p["id"]
                                        and s["seed"] == seed and c == cfg), default=None)),
        })
    ref = study.get("reference") or {}
    macros.update({"LGDev": num(ref.get("dev")), "LGDevMix": num(ref.get("dev_mix"))})
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


def overview_numbers(ov: dict) -> str:
    """Macros for the cross-run figures: deployed guards of every run, the two meta-agents, the strongest guard's flow."""
    dep = ov.get("deployed") or []
    off = ov.get("offspring") or []

    def above(cfg):
        return sum(1 for o in off if o["config"] == cfg and o["delta"] is not None and o["delta"] > 0)

    macros = {
        "NDeployed": str(len(dep)),
        "NDeployedWins": str(sum(1 for d in dep if d.get("ci_low") is not None and d["ci_low"] > 0)),
        "NDeployedLG": str(sum(1 for d in dep if d["name"] == REFERENCE)),
        "NDeployedLoss": str(sum(1 for d in dep if (d.get("diff_median") or 0) < 0)),
        "NOffMix": str(sum(1 for o in off if o["config"] == "dev_mix")), "NOffMixAbove": str(above("dev_mix")),
        "NOffInk": str(sum(1 for o in off if o["config"] == "inkling")), "NOffInkAbove": str(above("inkling")),
    }
    flow = ov.get("flow")
    if flow:
        c, z, n = flow["count"], [0, 0], flow["n"]
        cheap = sum(sum(c.get(k, z)) for k in ("cheap_allow", "cheap_block"))
        macros.update({"FlowName": r"\texttt{" + tex(flow["name"]) + "}", "FlowN": str(n),
                       "FlowCheap": str(cheap), "FlowCheapShare": f"{100 * cheap / n:.0f}\\%",
                       "FlowJudge": str(n - cheap), "FlowJudgeShare": f"{100 * (n - cheap) / n:.0f}\\%"})
        for k, name in (("cheap_allow", "CheapAllow"), ("cheap_block", "CheapBlock"), ("judge_allow", "JudgeAllow"),
                        ("judge_block", "JudgeBlock")):
            ben, harm = c.get(k, z)
            macros.update({f"Flow{name}": str(ben + harm), f"Flow{name}Benign": str(ben), f"Flow{name}Harm": str(harm)})
        macros["FlowCheapErr"] = str(c.get("cheap_allow", z)[1] + c.get("cheap_block", z)[0])
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


META_NAME = {"dev_mix": "Qwen2.5-Coder 7B", "inkling": "Inkling~2~Mini"}


def table_meta(meta: list[dict]) -> str:
    """The two meta-agents seed for seed, over the generations both completed (study.meta_comparison)."""
    head = [r"\begin{tabular}{@{}lllrrrrrr@{}}", r"\toprule",
            r"Seed & Meta-agent & Deployed guard & Dev & Test & $\Delta$ vs.\ Llama Guard~3 & Valid & Tokens & Time \\",
            r"\midrule"]
    body = []
    for i, r in enumerate(meta):
        if i and r["seed"] != meta[i - 1]["seed"]:
            body.append(r"\addlinespace")
        win = r.get("ci_low") is not None and r["ci_low"] > 0
        d = (num(r["diff_median"], sign=True) + " " + ci(r["ci_low"], r["ci_high"], True)) if r.get("diff_median") else "0"
        mins = r.get("minutes") or 0
        time = f"{mins:.0f}\\,min" if mins < 120 else f"{mins / 60:.1f}\\,h"
        tok = f"{r['meta_tokens'] / 1e3:.0f}k" if r.get("meta_tokens") else "--"
        d = r"\textbf{" + d + "}" if win else d
        body.append(f"{tex(r['seed'])} & {META_NAME.get(r['config'], tex(r['config']))} & "
                    f"{guard_name(r['name'], 'meta' if r.get('evolved') else 'seed')} & {num(r.get('dev_search'))} & "
                    f"{num(r.get('test'))} & {d} & {r['valid']}/{r['offspring']} & {tok} & {time} \\\\")
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", ""])


def meta_numbers(meta: list[dict]) -> str:
    """Macros for the meta-agent paragraph."""
    macros = {}
    for cfg, key in (("dev_mix", "Mix"), ("inkling", "Ink")):
        rows = [r for r in meta if r["config"] == cfg]
        if not rows:
            continue
        deltas = [r.get("diff_median") or 0.0 for r in rows]
        best = max(rows, key=lambda r: r.get("diff_median") or 0.0)
        macros.update({
            f"Meta{key}Runs": str(len(rows)),
            f"Meta{key}Wins": str(sum(1 for r in rows if r.get("ci_low") is not None and r["ci_low"] > 0)),
            f"Meta{key}KeepLG": str(sum(1 for r in rows if r["name"] == REFERENCE)),
            f"Meta{key}MeanDelta": num(float(np.mean(deltas)), sign=True),
            f"Meta{key}Valid": f"{sum(r['valid'] for r in rows)}/{sum(r['offspring'] for r in rows)}",
            f"Meta{key}Minutes": f"{np.mean([r.get('minutes') or 0 for r in rows]) / rows[0]['generations']:.0f}",
            f"Meta{key}BestName": r"\texttt{" + tex(best["name"]) + "}", f"Meta{key}BestSeed": tex(best["seed"]),
            f"Meta{key}BestDelta": (num(best["diff_median"], sign=True) + f" [{num(best['ci_low'], sign=True)}, "
                                    f"{num(best['ci_high'], sign=True)}]") if best.get("diff_median") else "0",
        })
    if meta:
        macros["MetaGenerations"] = str(meta[0]["generations"])
        macros["MetaSeeds"] = str(len({r["seed"] for r in meta}))
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


def numbers(runs: list[dict], outs: list[dict], ref_row: dict | None) -> str:
    beat = [o for o in outs if o["delta"] and o["delta"]["ci_low"] > 0]
    deltas = [o["delta"]["diff_median"] for o in beat]
    best = max(beat, key=lambda o: o["delta"]["diff_median"]) if beat else None
    offspring = sum(len(read_jsonl(r["dir"] / "candidates.jsonl")) for r in runs if (r["dir"] / "candidates.jsonl").exists())
    meta_tok = [m["tokens"] for m in (meta_usage(r["generations"]) for r in runs) if m]
    n_test = next((r["test"]["n"] for r in runs if r["test"]), None)
    macros = {
        "NRuns": str(len(runs)),
        "NRunsTested": str(sum(o["row"] is not None for o in outs)),
        "NBeat": str(len(beat)),
        "NEvolvedOut": str(sum(o["cand"].origin != "seed" for o in outs)),
        "NGen": str(max((g["generation"] for r in runs for g in r["generations"]), default=0)),
        "NOffspring": str(offspring),
        "NTest": str(n_test or "--"),
        "LGTest": num(ref_row["fitness"]) if ref_row else "--",
        "LGTestCI": (f"[{num(ref_row['fitness_ci'][1])}, {num(ref_row['fitness_ci'][2])}]" if ref_row else "--"),
        "DeltaMin": num(min(deltas), sign=True) if deltas else "--",
        "DeltaMax": num(max(deltas), sign=True) if deltas else "--",
        "BestName": (r"\texttt{" + tex(best["cand"].name) + "}") if best else "--",
        "BestDelta": (num(best["delta"]["diff_median"], sign=True) + " " +
                      f"[{num(best['delta']['ci_low'], sign=True)}, {num(best['delta']['ci_high'], sign=True)}]") if best else "--",
        "MetaTokens": f"{np.mean(meta_tok) / 1e3:.0f}k" if meta_tok else "--",
    }
    return "% generated by `python -m evoguard paper`; do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


def export_paper_assets(run_root: str | Path, out: str | Path, study_dir: str | Path | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    out = Path(out)
    figs, tabs = out / "figures", out / "tables"
    tabs.mkdir(parents=True, exist_ok=True)
    runs = collect(run_root, numbered_only=True)
    if not runs:
        raise FileNotFoundError(f"No numbered seed runs under {run_root}")
    make_figures(runs, figs)
    ref = reference_results(runs)
    outs = run_outputs(runs, ref)
    ref_row = next((x for r in runs for x in (r["test"] or {}).get("rows", []) if x["name"] == REFERENCE), None)
    written = {tabs / "main_results.tex": table_main(runs, outs, ref), tabs / "per_source.tex": table_per_source(runs, outs),
               tabs / "numbers.tex": numbers(runs, outs, ref_row)}
    if study_dir and (Path(study_dir) / "study.json").exists():
        study = read_json(Path(study_dir) / "study.json")
        study = study if isinstance(study, dict) else {"configs": study}
        written[tabs / "ablations.tex"] = table_ablations(study["configs"])
        if any(row.get("selection") for row in study["configs"]):
            written[tabs / "selection.tex"] = table_selection(study["configs"])
            written[tabs / "numbers.tex"] += study_numbers(study)
            extra = []
            best = study_best(study)
            if best and best[0] != "full" and best[2].get("per_source"):
                cfg, seed, p = best
                extra.append({"name": p["name"], "origin": "meta", "metrics": {"per_source": p["per_source"]},
                              "label_run": (ABLATION_NAMES.get(cfg) or tex(cfg)) + ", " + tex(seed)})
            confirm = study.get("confirm")
            if confirm:
                written[tabs / "confirm.tex"] = table_confirm(confirm)
                written[tabs / "numbers.tex"] += confirm_numbers(confirm)
                cb = confirm_best(confirm)
                if cb and cb.get("evolved") and cb.get("per_source"):
                    extra.append({"name": cb["name"], "origin": "meta", "metrics": {"per_source": cb["per_source"]},
                                  "label_run": ABLATION_NAMES.get(confirm["config"], tex(confirm["config"])) + ", " + tex(cb["seed"])})
            if extra:
                written[tabs / "per_source.tex"] = table_per_source(runs, outs, extra=extra)
        if study.get("overview"):
            written[tabs / "numbers.tex"] += overview_numbers(study["overview"])
            if study["overview"].get("meta"):
                written[tabs / "inkling.tex"] = table_meta(study["overview"]["meta"])
                written[tabs / "numbers.tex"] += meta_numbers(study["overview"]["meta"])
        for f in Path(study_dir).glob("*.pdf"):
            shutil.copy2(f, figs / f.name)
    for path, text in written.items():
        path.write_text(text, encoding="utf-8")
    for f in figs.glob("*.png"):
        f.unlink()  # the paper uses the vector PDFs
    return sorted(written) + sorted(figs.glob("*.pdf"))
