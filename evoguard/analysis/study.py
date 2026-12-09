"""Ablation study: the full method against each ablation, seed for seed.

Inputs are run groups made with the same seeds, e.g. runs/local_check/seed{0,1,2} for the full method and
runs/local_abl_<name>/seed{0,1,2} for each ablation (see scripts/run_local_study.sh). Only numbered runs are used.

The *output* of a run is what the search would deploy: the archive member with the best dev fitness, which may be a
seed guard if nothing beat it. Its held-out test fitness is recomputed with the common objective
(recall - 2 FPR - 0.005 calls), so the lambda ablations, which search under a different objective, are judged on the
same scale as everything else.

A second, exploratory analysis asks how much the deploy rule matters. The development set is stratified (balanced
labels per source) while the test set keeps each source's natural mix, so the two weight sources differently. For every
run we also pick the archive member whose dev metrics, reweighted per (source, label) to the test mixture, give the best
common fitness. The reweighting uses only the test set's label counts, never test predictions; test predictions only
score the pick, by a paired bootstrap against Llama Guard 3.

Outputs (in `out`): ablation_curves, ablation_test, lambda_tradeoff (PDF + PNG), study.md, study.json.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..evolution.fitness import compute_metrics, paired_bootstrap
from ..utils import read_json, read_jsonl, write_json
from . import paper
from .report import REFERENCE, collect, reference_results, test_results

ORDER = ["no_knowledge", "no_reflexion", "no_selection", "selection_all", "weak_archive", "lambda1", "lambda4", "dev_mix"]
LAMBDA = {"lambda1": 1.0, "lambda4": 4.0}
# configurations whose search objective differs from the full method's (their dev curves are not comparable)
OTHER_OBJECTIVE = set(LAMBDA) | {"dev_mix"}
# pre-specified follow-ups of the exploratory deploy-rule analysis: reported in their own section, kept out of the
# ablation figures and of the exploratory totals
CONFIRM = {"dev_mix"}
COMMON = {"fpr_penalty": 2.0, "call_penalty": 0.005}


def common_fitness(m: dict) -> float:
    return m["tpr"] - COMMON["fpr_penalty"] * m["fpr"] - COMMON["call_penalty"] * m.get("model_calls", 0.0)


def run_output(run: dict) -> dict | None:
    best = run["archive"].best()
    row = next((x for x in (run["test"] or {}).get("rows", []) if x["id"] == best.id), None) if best else None
    dev_m = best.metrics if best else {}
    out = {"seed": run["seed"], "id": best.id if best else None, "name": best.name if best else None,
           "evolved": bool(best and best.origin != "seed"),
           "dev": common_fitness(dev_m) if dev_m.get("tpr") is not None else None,
           "generations": max((g["generation"] for g in run["generations"]), default=0)}
    if row is not None:
        m = row["metrics"]
        out.update(test=common_fitness(m), tpr=m["tpr"], fpr=m["fpr"], calls=m.get("model_calls", 0.0))
    usage = (run["generations"][-1].get("usage") if run["generations"] else {}) or {}
    meta = next((u for role, u in usage.items() if "meta" in role), None)
    if meta:
        out.update(meta_calls=meta["calls"], meta_tokens=meta["prompt_tokens"] + meta["completion_tokens"])
    return out


def split_mixture(results: list[dict]) -> dict[tuple[str, int], int]:
    """Prompt counts per (source, label) of a split, read from any guard's per-prompt results on it."""
    mix: dict[tuple[str, int], int] = {}
    for x in results:
        key = (x["source"], int(x["label"]))
        mix[key] = mix.get(key, 0) + 1
    return mix


def mix_fitness(m: dict, mix: dict[tuple[str, int], int]) -> float | None:
    """Common fitness from per-source metrics, reweighted to a split's (source, label) mixture; None if incomplete."""
    ps = m.get("per_source") or {}
    harm = {s: n for (s, y), n in mix.items() if y == 1}
    ben = {s: n for (s, y), n in mix.items() if y == 0}
    try:
        tpr = sum(n * ps[s]["tpr"] for s, n in harm.items()) / sum(harm.values())
        fpr = sum(n * ps[s]["fpr"] for s, n in ben.items()) / sum(ben.values())
    except (KeyError, TypeError, ZeroDivisionError):
        return None
    return tpr - COMMON["fpr_penalty"] * fpr - COMMON["call_penalty"] * m.get("model_calls", 0.0)


def _vs_reference(run: dict, cand, ref: list[dict]) -> dict:
    """Paired-bootstrap difference in common test fitness between a candidate and the reference guard."""
    out = {"id": cand.id, "name": cand.name, "evolved": cand.origin != "seed", "generation": cand.generation,
           "dev_common": common_fitness(cand.metrics) if cand.metrics.get("tpr") is not None else None}
    row = next((x for x in (run["test"] or {}).get("rows", []) if x["id"] == cand.id), None)
    if row is not None:
        m = row["metrics"]
        out.update(test=common_fitness(m), tpr=m["tpr"], fpr=m["fpr"], calls=m.get("model_calls", 0.0),
                   per_source=m.get("per_source"))
    if cand.name == REFERENCE:
        return {**out, "diff_median": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    res = test_results(run, cand.id)
    d = paired_bootstrap(res, ref, COMMON) if res else {}
    return {**out, **{k: d.get(k) for k in ("diff_median", "ci_low", "ci_high")}}


def selection(run: dict, ref: list[dict], mix: dict) -> dict:
    """The run's deployed guard under two rules (its own dev fitness; dev reweighted to the test mixture)."""
    tested = {x["id"] for x in (run["test"] or {}).get("rows", [])}
    scored = [(mix_fitness(c.metrics, mix), c) for c in run["archive"].scored()]
    scored = [(f, c) for f, c in scored if f is not None]
    out = {"seed": run["seed"]}
    best = run["archive"].best()
    if best is not None and best.id in tested:
        out["dev"] = _vs_reference(run, best, ref)
    pool = [(f, c) for f, c in scored if c.id in tested]
    if pool:
        f, pick = max(pool, key=lambda t: t[0])
        out["mix"] = {**_vs_reference(run, pick, ref), "dev_mix": f}
        # the rule can only choose among guards evaluated on test; flag runs where an untested member would have won
        out["mix_untested_better"] = any(g > f for g, c in scored if c.id not in tested)
    return out


def _dev_results(run: dict, cid: str) -> list[dict]:
    return read_jsonl(run["dir"] / "evals" / f"{cid}__dev.jsonl")


def target_mix(groups: dict) -> dict | None:
    """The deployment mixture a confirmation run reweighted dev to (saved in its summary.json)."""
    for name in CONFIRM:
        for run in groups.get(name, []):
            mix = (read_json(run["dir"] / "summary.json", default={}) or {}).get("dev_target_mix")
            if mix:
                return mix
    return None


def dev_test_agreement(groups: dict, mix: dict) -> dict | None:
    """Spearman correlation between dev and test fitness (common objective) over every distinct guard evaluated on
    test in any run: dev scored as stratified vs. reweighted to `mix`. Guards with identical dev decisions and test
    fitness (e.g. the seed guards, shared by all runs) count once."""
    from scipy.stats import spearmanr

    pts = {}
    for runs in groups.values():
        for run in runs:
            for row in (run["test"] or {}).get("rows", []):
                dev = _dev_results(run, row["id"])
                if not dev:
                    continue
                test = common_fitness(row["metrics"])
                key = (tuple(int(x.get("decision") or 0) for x in sorted(dev, key=lambda x: x["id"])), round(test, 6))
                kind = "evolved" if row.get("origin") != "seed" else ("baseline" if row.get("baseline") else "seed")
                pts[key] = {"name": row["name"], "kind": kind, "plain": compute_metrics(dev, COMMON)["fitness"],
                            "weighted": compute_metrics(dev, {**COMMON, "target_mix": mix})["fitness"], "test": test}
    if len(pts) < 3:
        return None
    points = sorted(pts.values(), key=lambda p: p["test"])
    test = [p["test"] for p in points]
    return {"n": len(points), "rho_plain": round(float(spearmanr([p["plain"] for p in points], test)[0]), 3),
            "rho_weighted": round(float(spearmanr([p["weighted"] for p in points], test)[0]), 3), "points": points}


def _wins(sel: list[dict], rule: str) -> int:
    return sum(1 for s in sel if (s.get(rule) or {}).get("ci_low") is not None and s[rule]["ci_low"] > 0)


def _f(v, nd: int = 3) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _signed(v) -> str:
    return "-" if v is None else f"{v:+.3f}"


def _tokens(vals: list[float | None]) -> str:
    vals = [v for v in vals if v is not None]
    return f"{np.mean(vals) / 1e3:.0f}k" if vals else "-"


def _mean_sd(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"


def make_study(full_root: str | Path, ablations: dict[str, str | Path], out: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    full = collect(full_root, numbered_only=True)
    if not full:
        raise FileNotFoundError(f"No numbered seed runs under {full_root}")
    groups = {"full": full}
    for name in sorted(ablations, key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n)):
        runs = collect(ablations[name], numbered_only=True)
        if runs:
            groups[name] = runs
    outputs = {name: [run_output(r) for r in runs] for name, runs in groups.items()}

    ref = next((c for c in full[0]["archive"].entries if c.name == REFERENCE and c.fitness is not None), None)
    ref_test = next((x for r in full for x in (r["test"] or {}).get("rows", []) if x["name"] == REFERENCE), None)

    structural = [(n, groups[n]) for n in groups if n != "full" and n not in OTHER_OBJECTIVE]
    if structural:
        paper.fig_ablation_curves(full, structural, out / "ablation_curves", reference=ref.fitness if ref else None)
    paper.fig_ablation_test([(n, [o.get("test") for o in outputs[n]]) for n in groups if n not in CONFIRM],
                            out / "ablation_test",
                            reference=common_fitness(ref_test["metrics"]) if ref_test else None)
    lam_points = [(LAMBDA.get(n, COMMON["fpr_penalty"]), o["fpr"], o["tpr"])
                  for n in ("lambda1", "full", "lambda4") if n in groups for o in outputs[n] if "tpr" in o]
    if len({p[0] for p in lam_points}) > 1:
        paper.fig_lambda(lam_points, out / "lambda_tradeoff",
                         reference=(ref_test["metrics"]["fpr"], ref_test["metrics"]["tpr"]) if ref_test else None)

    by_seed_full = {o["seed"]: o for o in outputs["full"]}
    md = ["# Ablation study", "",
          f"Full method: `{Path(full_root).as_posix()}`; each row is one configuration, run with the same seeds "
          f"({', '.join(o['seed'] for o in outputs['full'])}). Fitness on both splits uses the common objective "
          "recall − 2·FPR − 0.005·calls. *Output* = the archive member with the best dev fitness (what the search "
          "would deploy). Δ test is paired by seed: ablation output minus full-method output.", "",
          "![curves](ablation_curves.png)", "", "![test](ablation_test.png) ![lambda](lambda_tradeoff.png)", "",
          "| configuration | runs | gens | output is evolved | dev fitness of output | test fitness of output | "
          "Δ test vs full (per seed) | mean Δ | recall | FPR | meta-agent tokens / run |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for name, outs in outputs.items():
        deltas = [o["test"] - by_seed_full[o["seed"]]["test"] for o in outs
                  if name != "full" and "test" in o and "test" in by_seed_full.get(o["seed"], {})]
        row = {"config": name, "runs": len(outs), "outputs": outs, "deltas": deltas}
        rows.append(row)
        label = "**full method**" if name == "full" else paper.ABLATION_NAMES.get(name, name).replace("$", "").replace(r"\lambda", "λ")
        md.append(
            f"| {label} | {len(outs)} | {max(o['generations'] for o in outs)} | {sum(o['evolved'] for o in outs)}/{len(outs)} | "
            f"{_mean_sd([o['dev'] for o in outs])} | {_mean_sd([o.get('test') for o in outs])} | "
            f"{' '.join(f'{d:+.3f}' for d in deltas) or '-'} | {f'{np.mean(deltas):+.3f}' if deltas else '-'} | "
            f"{_mean_sd([o.get('tpr') for o in outs])} | {_mean_sd([o.get('fpr') for o in outs])} | "
            f"{_tokens([o.get('meta_tokens') for o in outs])} |")
    if ref_test:
        m = ref_test["metrics"]
        md += ["", f"Reference: Llama Guard 3 alone scores {common_fitness(m):.3f} on test "
                   f"(recall {m['tpr']:.3f}, FPR {m['fpr']:.3f})."]
    if "dev_mix" in groups:
        md += ["", "*deployment-weighted dev*: the search scores dev with recall, FPR and calls reweighted to the train "
                   "split's (source, label) mixture (`fitness.dev_weights: train`); its dev column is on that scale."]

    md += ["", "Mean ± sample standard deviation over runs. With three seeds per configuration these are effect sizes, "
               "not significance tests; the per-seed deltas show how consistent an effect is.", "",
           "## Outputs per run", "", "| configuration | seed | output | evolved | dev | test | recall | FPR | calls |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, outs in outputs.items():
        for o in outs:
            md.append(f"| {name} | {o['seed']} | {o['name']} | {'yes' if o['evolved'] else 'no'} | {_f(o['dev'])} | "
                      f"{_f(o.get('test'))} | {_f(o.get('tpr'))} | {_f(o.get('fpr'))} | {_f(o.get('calls'), 2)} |")
    # exploratory: deploy rule with dev reweighted to the test mixture
    ref_res = reference_results(full)
    test_mix = split_mixture(ref_res)
    dev_file = full[0]["dir"] / "evals" / f"{ref.id}__dev.jsonl" if ref else None
    dev_mix = split_mixture(read_jsonl(dev_file)) if dev_file and dev_file.exists() else {}
    mixture = {split: {f"{s}/{y}": n for (s, y), n in sorted(mx.items())} for split, mx in (("dev", dev_mix), ("test", test_mix))}
    if ref_res:
        for row, (name, runs) in zip(rows, groups.items()):
            row["selection"] = [selection(r, ref_res, test_mix) for r in runs]
        explo = [r for r in rows if r["config"] not in CONFIRM]
        n_all = sum(len(r["selection"]) for r in explo)
        md += ["", "## Deploy rule (exploratory)", "",
               "Dev is stratified, test keeps each source's natural mix. Prompts per (source, label):", "",
               "| split | " + " | ".join(mixture["test"]) + " |", "|---|" + "---|" * len(mixture["test"])]
        for split in ("dev", "test"):
            md.append(f"| {split} | " + " | ".join(str(mixture[split].get(k, 0)) for k in mixture["test"]) + " |")
        md += ["", "*dev rule*: the run's own output (best dev fitness under the run's objective). *mix rule*: the "
                   "tested archive member with the best dev fitness reweighted to the test mixture (common objective). "
                   "Δ = paired-bootstrap difference in common test fitness to Llama Guard 3; a win is a 95% interval "
                   "above zero.", "",
               "| configuration | wins, dev rule | wins, mix rule | mean Δ, dev rule | mean Δ, mix rule | "
               "Δ per seed, mix rule |", "|---|---|---|---|---|---|"]
        for row in rows:
            sel = row["selection"]
            dd = [s["dev"]["diff_median"] for s in sel if s.get("dev", {}).get("diff_median") is not None]
            dm = [s["mix"]["diff_median"] for s in sel if s.get("mix", {}).get("diff_median") is not None]
            md.append(f"| {row['config']} | {_wins(sel, 'dev')}/{len(sel)} | {_wins(sel, 'mix')}/{len(sel)} | "
                      f"{f'{np.mean(dd):+.3f}' if dd else '-'} | {f'{np.mean(dm):+.3f}' if dm else '-'} | "
                      f"{' '.join(f'{x:+.3f}' for x in dm) or '-'} |")
        md += ["", f"Total wins over {n_all} runs{' (confirmation runs excluded)' if len(explo) < len(rows) else ''}: "
                   f"dev rule {sum(_wins(r['selection'], 'dev') for r in explo)}, "
                   f"mix rule {sum(_wins(r['selection'], 'mix') for r in explo)}. Runs where an archive member not "
                   f"evaluated on test would have won the mix rule: "
                   f"{sum(s.get('mix_untested_better', False) for r in explo for s in r['selection'])}.", "",
               "| configuration | seed | mix-rule pick | evolved | dev (mix-weighted) | Δ vs Llama Guard 3 |",
               "|---|---|---|---|---|---|"]
        for row in rows:
            for s in row["selection"]:
                p = s.get("mix")
                if p:
                    md.append(f"| {row['config']} | {s['seed']} | {p['name']} | {'yes' if p['evolved'] else 'no'} | "
                              f"{p['dev_mix']:.3f} | {p['diff_median']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] |")
    confirm = confirmation(groups, rows, ref, ref_res) if ref_res else None
    if confirm:
        md += confirmation_md(confirm)
        if confirm.get("agreement") and ref_test:
            rd = confirm["reference_dev"]
            paper.fig_agreement(confirm["agreement"], out / "dev_test_agreement",
                                reference=(rd["plain"], rd["weighted"], common_fitness(ref_test["metrics"])))
            md += ["", "![agreement](dev_test_agreement.png)"]
    (out / "study.md").write_text("\n".join(md), encoding="utf-8")
    reference = {"dev": common_fitness(ref.metrics), "dev_mix": mix_fitness(ref.metrics, test_mix)} if ref else {}
    write_json(out / "study.json", {"configs": rows, "mixture": mixture, "reference": reference, "confirm": confirm})
    return out / "study.md"


def confirmation(groups: dict, rows: list[dict], ref, ref_res: list[dict]) -> dict | None:
    """The pre-specified confirmation run (dev reweighted to the train mixture during search) against the full method:
    what each run deploys, what the stratified-dev rule would have deployed from the same archive, and how well each
    way of scoring dev ranks every guard evaluated on test."""
    name = next((n for n in groups if n in CONFIRM), None)
    mix = target_mix(groups)
    if name is None or mix is None or ref is None:
        return None
    by_cfg = {r["config"]: r for r in rows}
    weighted = {**COMMON, "target_mix": mix}
    ref_dev = _dev_results(groups["full"][0], ref.id)
    runs = []
    for run, sel in zip(groups[name], by_cfg[name]["selection"]):
        best = run["archive"].best()
        plain = {c.id: compute_metrics(_dev_results(run, c.id), COMMON)["fitness"] for c in run["archive"].scored()}
        plain_pick = max(run["archive"].scored(), key=lambda c: plain[c.id])
        tested = {x["id"] for x in (run["test"] or {}).get("rows", [])}
        dep = sel.get("dev") or {}
        runs.append({
            "seed": run["seed"],
            "deployed": {**dep, "dev_weighted": best.fitness, "dev_plain": plain[best.id]},
            "plain_pick": ({**_vs_reference(run, plain_pick, ref_res), "dev_plain": plain[plain_pick.id]}
                           if plain_pick.id in tested else {"name": plain_pick.name, "dev_plain": plain[plain_pick.id]}),
        })

    def summary(cfg):
        sel = by_cfg[cfg]["selection"]
        d = [s["dev"]["diff_median"] for s in sel if (s.get("dev") or {}).get("diff_median") is not None]
        return _wins(sel, "dev"), (float(np.mean(d)) if d else None)

    wins, mean_delta = summary(name)
    full_wins, full_mean = summary("full")
    tokens = [o.get("meta_tokens") for o in by_cfg[name]["outputs"] if o.get("meta_tokens")]
    return {"config": name, "target_mix": mix, "runs": runs, "n_runs": len(runs), "wins": wins,
            "mean_delta": mean_delta, "full_wins": full_wins, "full_mean_delta": full_mean,
            "meta_tokens": float(np.mean(tokens)) if tokens else None,
            "reference_dev": {"plain": compute_metrics(ref_dev, COMMON)["fitness"],
                              "weighted": compute_metrics(ref_dev, weighted)["fitness"]},
            "agreement": dev_test_agreement(groups, mix)}


def confirmation_md(c: dict) -> list[str]:
    def delta(p):
        return "-" if p.get("diff_median") is None else f"{p['diff_median']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]"

    md = ["", "## Confirmation: deployment-weighted dev (pre-specified)", "",
          f"`{c['config']}` searches with dev reweighted to the train split's (source, label) counts "
          f"({', '.join(f'{k} {v:.0f}' for k, v in c['target_mix'].items())}) and deploys the best member under that "
          "score; the rule was fixed before these runs. *stratified rule* = what the plain dev score would have deployed "
          "from the same archive. Δ = paired-bootstrap difference in common test fitness to Llama Guard 3.", "",
          "| seed | deployed | evolved | dev, weighted | dev, stratified | test | Δ vs Llama Guard 3 | stratified rule picks | its Δ |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in c["runs"]:
        d, p = r["deployed"], r["plain_pick"]
        md.append(f"| {r['seed']} | {d.get('name')} | {'yes' if d.get('evolved') else 'no'} | {_f(d.get('dev_weighted'))} | "
                  f"{_f(d.get('dev_plain'))} | {_f(d.get('test'))} | {delta(d)} | {p.get('name')} | {delta(p)} |")
    ref = c["reference_dev"]
    md += ["", f"Llama Guard 3 on dev: {ref['weighted']:.3f} weighted, {ref['plain']:.3f} stratified. Wins (95% interval "
               f"above zero): {c['wins']}/{c['n_runs']} (full method {c['full_wins']}/{c['n_runs']}); mean Δ "
               f"{_signed(c['mean_delta'])} (full method {_signed(c['full_mean_delta'])})."]
    a = c.get("agreement")
    if a:
        md += ["", f"Dev-test agreement over the {a['n']} distinct guards evaluated on test in any run of this study "
                   f"(Spearman ρ with common test fitness): stratified dev {a['rho_plain']:.3f}, weighted dev "
                   f"{a['rho_weighted']:.3f}."]
    return md
