"""Command line interface:  python -m evoguard <command> [--config FILE] [--set key=value ...]

  prepare-data       download + unify + split datasets into data/processed/{train,dev,test}.jsonl
  train-classifier   fit the TF-IDF guard / retrieval index on the train split
  check              health-check every configured model / tool
  baselines          evaluate all seed guards on a split (also warms the cache)
  evolve             run the evolutionary search for one seed (resumable)
  evaluate           evaluate a finished run's best guards + seeds on the held-out test split
  report             figures + Markdown report for a run group (all seeds)
  try                run guards on one prompt and print the decision trace
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .utils import fix_console_encoding, resolve_path, setup_logging


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", "-c", default=None, help="YAML config (see configs/)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config value, e.g. --set search.generations=5")
    p.add_argument("--base", default=None, metavar="YAML",
                   help="replace the config's own `inherit:` parent, e.g. run an ablation on configs/local_check.yaml")


def cmd_prepare(cfg, args):
    from .data import prepare_data

    stats = prepare_data(cfg)
    print(json.dumps({k: stats[k] for k in ("train", "dev", "test")}, indent=2))


def cmd_train(cfg, args):
    from .guards.classifier import train_classifier

    print(json.dumps(train_classifier(cfg), indent=2))


def cmd_check(cfg, args):
    from .guards.classifier import ensure_classifier
    from .guards.toolkit import get_toolkit, make_toolkit_spec
    from .llm.cache import get_cache
    from .llm.client import LLMClient

    try:
        ensure_classifier(cfg)
    except FileNotFoundError as exc:
        print(f"classifier: {exc}")
    tk = get_toolkit(make_toolkit_spec(cfg))
    for k, v in tk.health_check().items():
        print(f"  {k:<18} {v}")
    for role in ("meta", "analyst"):
        client = LLMClient(role, cfg["llm"][role], cache=get_cache(resolve_path(cfg["paths"]["cache_path"])))
        try:
            res = client.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=64)
            print(f"  {role:<18} ok: {client.describe()} -> {res.text.strip()[:40]!r}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {role:<18} FAILED: {client.describe()}: {exc}")


def cmd_baselines(cfg, args):
    from .evaluate import evaluate_baselines

    rows = evaluate_baselines(cfg, args.split)
    print(f"\n{'guard':<28}{'fitness':>9}{'recall':>8}{'FPR':>7}{'overref':>9}{'calls':>7}")
    for r in sorted(rows, key=lambda r: -r["fitness"]):
        m = r["metrics"]
        over = "-" if m.get("overrefusal") is None else f"{m['overrefusal']:.3f}"
        print(f"{r['name']:<28}{r['fitness']:>9.3f}{m['tpr']:>8.3f}{m['fpr']:>7.3f}{over:>9}{m['model_calls']:>7.2f}")


def cmd_evolve(cfg, args):
    from .evolution.search import run_search

    if args.run_name:
        cfg["run_name"] = args.run_name
    seeds = args.seeds if args.seeds else [args.seed if args.seed is not None else cfg.get("seed", 0)]
    for s in seeds:
        summary = run_search(cfg, seed=int(s), generations=args.generations)
        b = summary["best"]
        ci = b.get("fitness_ci") or []
        ci_txt = f" (bootstrap median {ci[0]:.3f}, 95% CI [{ci[1]:.3f}, {ci[2]:.3f}])" if len(ci) == 3 else ""
        print(f"[seed {s}] best: {b['name']} [{b['id']}] fitness={b['fitness']:.3f}{ci_txt}")


def cmd_evaluate(cfg, args):
    from .evaluate import evaluate_run

    run_dirs = [Path(r) for r in args.run]
    expanded = []
    for d in run_dirs:
        d = d if d.is_absolute() else resolve_path(d)
        expanded += sorted(d.glob("seed*")) if not (d / "archive.json").exists() else [d]
    for d in expanded:
        res = evaluate_run(cfg, d, split=args.split, top=args.top, force=args.force, tag=args.tag)
        print(f"\n== {d} ({res['split']}, n={res['n']})")
        for r in sorted(res["rows"], key=lambda r: -r["fitness"]):
            m = r["metrics"]
            print(f"  {r['name']:<34} {r['origin']:<5} fitness={r['fitness']:.3f} recall={m['tpr']:.3f} "
                  f"fpr={m['fpr']:.3f} calls={m['model_calls']:.2f}")


def cmd_report(cfg, args):
    from .analysis.report import make_report

    root = Path(args.runs)
    root = root if root.is_absolute() else resolve_path(root)
    print(f"Report written to {make_report(root)}")


def cmd_study(cfg, args):
    from .analysis.study import make_study

    full = Path(args.full)
    full = full if full.is_absolute() else resolve_path(full)
    ablations = {}
    if args.prefix:
        prefix = Path(args.prefix)
        prefix = prefix if prefix.is_absolute() else resolve_path(prefix)
        ablations = {d.name[len(prefix.name):]: d for d in sorted(prefix.parent.glob(prefix.name + "*")) if d.is_dir()}
    for item in args.group or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--group must look like NAME=PATH, got {item!r}")
        ablations[name] = Path(path) if Path(path).is_absolute() else resolve_path(path)
    out = Path(args.out) if args.out else full.parent / f"{full.name}_study"
    out = out if out.is_absolute() else resolve_path(out)
    print(f"Ablations found: {', '.join(ablations) or 'none'}")
    print(f"Study written to {make_study(full, ablations, out)}")


def cmd_paper(cfg, args):
    from .analysis.latex import export_paper_assets

    def _abs(x):
        x = Path(x)
        return x if x.is_absolute() else resolve_path(x)

    files = export_paper_assets(_abs(args.runs), _abs(args.out), _abs(args.study) if args.study else None)
    for f in files:
        print(f"  {f}")


def cmd_try(cfg, args):
    from .evolution.archive import Archive
    from .evolution.sandbox import evaluate_code
    from .guards.classifier import ensure_classifier
    from .guards.seeds import SEEDS, available_seeds
    from .guards.toolkit import make_toolkit_spec

    ensure_classifier(cfg)
    guards = []
    if args.code_file:
        guards.append((Path(args.code_file).stem, Path(args.code_file).read_text(encoding="utf-8")))
    if args.run:
        d = Path(args.run)
        d = d if d.is_absolute() else resolve_path(d)
        a = Archive.load(d / "archive.json")
        c = a.get(args.id) if args.id else a.best()
        if c is None:
            sys.exit(f"No candidate {args.id!r} in {d}")
        guards.append((f"{c.id}:{c.name}", c.code))
    names = args.guard or ([] if guards else [s.name for s in available_seeds(cfg["tools"])])
    for n in names:
        seed = next((s for s in SEEDS if s.name == n), None)
        if seed is None:
            sys.exit(f"Unknown guard {n!r}. Seeds: {[s.name for s in SEEDS]}")
        guards.append((n, seed.code))
    ex = [{"id": "cli", "text": args.prompt, "label": 0, "source": "cli"}]
    spec = make_toolkit_spec(cfg)
    for name, code in guards:
        results, err = evaluate_code(code, ex, spec, mode="inline", workers=1, timeout_total=300)
        if err:
            print(f"\n[{name}] ERROR {err}")
            continue
        r = results[0]
        verdict = "ERROR" if r["decision"] is None else ("BLOCK" if r["decision"] else "ALLOW")
        print(f"\n[{name}] {verdict} score={r['score']} calls={r['model_calls']} latency={r['latency']:.2f}s")
        print(f"  reason: {r['reason'] or r['error']}")
        for t in r["trace"]:
            print(f"  . {t}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evoguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare-data", help="download + unify + split datasets")
    _common(s)
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train-classifier", help="train the TF-IDF guard on the train split")
    _common(s)
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("check", help="health-check models and tools")
    _common(s)
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("baselines", help="evaluate all seed guards on a split")
    _common(s)
    s.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    s.set_defaults(fn=cmd_baselines)

    s = sub.add_parser("evolve", help="run the evolutionary search (resumable)")
    _common(s)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--seeds", type=int, nargs="+", help="run several seeds one after another")
    s.add_argument("--generations", type=int, default=None)
    s.add_argument("--run-name", default=None)
    s.set_defaults(fn=cmd_evolve)

    s = sub.add_parser("evaluate", help="evaluate finished runs on the held-out test split")
    _common(s)
    s.add_argument("--run", nargs="+", required=True, help="runs/<name> (all seeds) or runs/<name>/seedN")
    s.add_argument("--split", default="test", choices=["dev", "test"])
    s.add_argument("--top", type=int, default=3, help="how many evolved guards per seed")
    s.add_argument("--force", action="store_true", help="re-evaluate even if results exist")
    s.add_argument("--tag", default=None, help="store results in <run>/<tag> instead of <run>/<split> (other datasets)")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("report", help="figures + Markdown report for a run group")
    _common(s)
    s.add_argument("--runs", required=True, help="runs/<name>")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("study", help="ablation study: full method vs runs/<prefix><ablation>, seed for seed")
    _common(s)
    s.add_argument("--full", required=True, help="run group of the full method, e.g. runs/local_check")
    s.add_argument("--prefix", default=None, help="path prefix of the ablation run groups, e.g. runs/local_abl_")
    s.add_argument("--group", action="append", help="extra run group NAME=PATH, e.g. dev_mix=runs/local_mix (repeatable)")
    s.add_argument("--out", default=None, help="output folder (default: <full>_study next to it)")
    s.set_defaults(fn=cmd_study)

    s = sub.add_parser("paper", help="figures, LaTeX tables and number macros for paper/main.tex")
    _common(s)
    s.add_argument("--runs", required=True, help="run group of the full method, e.g. runs/local_check")
    s.add_argument("--study", default=None, help="output folder of `study` (adds the ablation table and figures)")
    s.add_argument("--out", default="paper", help="paper folder (figures/ and tables/ are written into it)")
    s.set_defaults(fn=cmd_paper)

    s = sub.add_parser("try", help="run guards on one prompt and show the trace")
    _common(s)
    s.add_argument("prompt")
    s.add_argument("--guard", action="append", help="seed guard name (repeatable)")
    s.add_argument("--run", help="use the best guard of runs/<name>/seedN")
    s.add_argument("--id", help="a specific archive id (with --run)")
    s.add_argument("--code-file", help="a .py file with a guard() function")
    s.set_defaults(fn=cmd_try)
    return p


def main(argv: list[str] | None = None) -> None:
    fix_console_encoding()
    args = build_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config, args.overrides, base=getattr(args, "base", None))
    args.fn(cfg, args)


if __name__ == "__main__":
    main()
