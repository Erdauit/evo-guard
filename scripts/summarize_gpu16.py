"""Summary of the 16 GB GPU runs: what each run deploys, on the held-out test set and on EAEU Guardrail Bench.

    python scripts/summarize_gpu16.py runs/gpu16_14b runs/gpu16_inkling --out runs/gpu16_summary

The deployed guard is the best archive member on dev (`Archive.best`), as in the paper. Differences to Llama Guard 3
are paired bootstraps on the same prompts under the common objective (lambda = 2).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evoguard.config import DEFAULTS  # noqa: E402
from evoguard.evolution.archive import Archive  # noqa: E402
from evoguard.evolution.fitness import compute_metrics, paired_bootstrap  # noqa: E402
from evoguard.utils import read_jsonl  # noqa: E402

FC = {**DEFAULTS["fitness"], "dev_weights": None}
LG = "g00_llama_guard_3"
REF_RUN = Path("runs/gpu16_14b/seed0")


def rows_for(run: Path) -> list[dict]:
    out = []
    for seed_dir in sorted(run.glob("seed*")):
        best = Archive.load(seed_dir / "archive.json").best()
        for data in ("test", "eaeu"):
            f, ref = seed_dir / data / f"{best.id}.jsonl", seed_dir / data / f"{LG}.jsonl"
            if not ref.exists():  # the weak-archive runs have no Llama Guard 3; the prompts are the same in every run
                ref = REF_RUN / data / f"{LG}.jsonl"
            if not f.exists() or not ref.exists():
                print(f"missing {f if not f.exists() else ref}", file=sys.stderr)
                continue
            res, base = read_jsonl(f), read_jsonl(ref)
            assert {r["id"] for r in res} == {r["id"] for r in base}, f"{f} and {ref} cover different prompts"
            groups = {"all": lambda r: True}
            if data == "eaeu":
                groups.update({s: (lambda r, s=s: r["source"] == s) for s in sorted({r["source"] for r in res})})
            for g, keep in groups.items():
                a, b = [r for r in res if keep(r)], [r for r in base if keep(r)]
                m, d = compute_metrics(a, FC), paired_bootstrap(a, b, FC)
                out.append({"run": run.name, "seed": seed_dir.name, "deployed": best.name, "id": best.id,
                            "generation": best.generation, "evolved": best.origin != "seed", "dev_fitness": best.fitness, "data": data, "group": g,
                            "n": m["n"], "n_harmful": m["n_harmful"], "fitness": m["fitness"], "recall": m["tpr"],
                            "fpr": m["fpr"], "calls": m["model_calls"], "errors": m["error_rate"],
                            "lg_fitness": compute_metrics(b, FC)["fitness"], "paired": d})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = [r for run in args.runs for r in rows_for(run)]
    for r in rows:
        print(f"{r['run']} {r['seed']} {r['deployed'][:38]:<38} g{r['generation']} {r['data']}/{r['group']:<9} n={r['n']:<4}"
              f" fit={r['fitness']:.3f} rec={r['recall']:.3f} fpr={r['fpr']:.3f} LG={r['lg_fitness']:.3f} {json.dumps(r['paired'])}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "deployed.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        flat = [{**{k: v for k, v in r.items() if k != "paired"}, **{f"paired_{k}": v for k, v in r["paired"].items()}} for r in rows]
        with (args.out / "deployed.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)
