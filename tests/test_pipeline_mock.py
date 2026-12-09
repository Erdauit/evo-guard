"""End-to-end offline run: data -> classifier -> seeds -> 2 generations -> test eval -> report."""
from evoguard.analysis.report import make_report
from evoguard.analysis.latex import export_paper_assets
from evoguard.analysis.study import make_study
from evoguard.data import prepare_data
from evoguard.evaluate import evaluate_run
from evoguard.evolution.archive import Archive
from evoguard.evolution.search import run_dir_for, run_search
from evoguard.guards.classifier import train_classifier
from evoguard.guards.seeds import SEEDS
from evoguard.utils import read_jsonl


def test_end_to_end_mock(mock_cfg):
    prepare_data(mock_cfg)
    train_classifier(mock_cfg)
    summary = run_search(mock_cfg, seed=0)
    run_dir = run_dir_for(mock_cfg, 0)

    archive = Archive.load(run_dir / "archive.json")
    seeds = [c for c in archive.entries if c.origin == "seed"]
    assert len(seeds) == len(SEEDS)  # mock config enables every tool
    assert all(c.status == "ok" for c in seeds)
    gens = read_jsonl(run_dir / "generations.jsonl")
    assert [g["generation"] for g in gens] == [0, 1, 2]
    assert len(read_jsonl(run_dir / "candidates.jsonl")) == 4  # 2 generations x 2 offspring
    assert (run_dir / "prompts" / "gen01.md").exists()
    assert summary["best"]["fitness"] is not None

    # resuming a finished run is a no-op
    run_search(mock_cfg, seed=0)
    assert len(read_jsonl(run_dir / "generations.jsonl")) == 3

    res = evaluate_run(mock_cfg, run_dir, split="test", top=2)
    assert res["rows"] and all("fitness" in r for r in res["rows"])

    report = make_report(run_dir.parent)
    assert report.exists()
    for fig in ("search_dynamics", "roc_dev", "roc_test", "delta_test", "cost_test", "per_source_test"):
        assert (report.parent / f"{fig}.pdf").exists() and (report.parent / f"{fig}.png").exists(), fig

    # the ablation study runs on any pair of run groups with matching seeds (here: the run against itself)
    study = make_study(run_dir.parent, {"no_knowledge": run_dir.parent, "lambda4": run_dir.parent},
                       run_dir.parent / "study")
    text = study.read_text(encoding="utf-8")
    assert "| no knowledge |" in text and "+0.000" in text  # identical runs: zero difference per seed
    assert (study.parent / "ablation_test.png").exists() and (study.parent / "ablation_curves.png").exists()

    # paper assets: LaTeX tables, number macros and vector figures
    files = export_paper_assets(run_dir.parent, run_dir.parent / "paper", study.parent)
    names = {f.name for f in files}
    assert {"main_results.tex", "per_source.tex", "numbers.tex", "ablations.tex", "roc_test.pdf"} <= names
    numbers = (run_dir.parent / "paper" / "tables" / "numbers.tex").read_text(encoding="utf-8")
    assert "\\newcommand{\\NRuns}{1}" in numbers

    # exploratory deploy rule: dev reweighted to the test mixture, compared with Llama Guard 3 on test
    assert "## Deploy rule (exploratory)" in text
    assert "selection.tex" in names and "\\newcommand{\\NWinsMix}" in numbers


def test_search_with_dev_weights(mock_cfg):
    """dev_weights=train: the search scores dev under the train mixture; held-out evaluation stays unweighted."""
    from evoguard.evolution.fitness import compute_metrics
    from evoguard.evolution.search import search_fitness_cfg

    prepare_data(mock_cfg)
    train_classifier(mock_cfg)
    mock_cfg["fitness"]["dev_weights"] = "train"
    mock_cfg["search"]["generations"] = 1
    fcfg = search_fitness_cfg(mock_cfg)
    assert fcfg["target_mix"] and "target_mix" not in mock_cfg["fitness"]
    summary = run_search(mock_cfg, seed=0)
    assert summary["dev_target_mix"] == fcfg["target_mix"]
    run_dir = run_dir_for(mock_cfg, 0)
    archive = Archive.load(run_dir / "archive.json")
    for c in archive.scored():
        results = read_jsonl(run_dir / "evals" / f"{c.id}__dev.jsonl")
        assert abs(compute_metrics(results, fcfg)["fitness"] - c.fitness) < 1e-9
        assert "unweighted" in c.metrics
    assert "deployment mixture" in (run_dir / "prompts" / "gen01.md").read_text(encoding="utf-8")
    res = evaluate_run(mock_cfg, run_dir, split="test", top=1)
    assert res["rows"] and all("unweighted" not in r["metrics"] for r in res["rows"])

    # the study reports a dev_mix group as a confirmation (here against itself), and the paper gets its table
    study = make_study(run_dir.parent, {"dev_mix": run_dir.parent}, run_dir.parent / "study")
    assert "## Confirmation: deployment-weighted dev" in study.read_text(encoding="utf-8")
    files = export_paper_assets(run_dir.parent, run_dir.parent / "paper", study.parent)
    assert "confirm.tex" in {f.name for f in files}
    numbers = (run_dir.parent / "paper" / "tables" / "numbers.tex").read_text(encoding="utf-8")
    assert "\\newcommand{\\NConfirmRuns}{1}" in numbers and "\\newcommand{\\RhoW}" in numbers


def test_seed_guards_pass_sandbox():
    from evoguard.evolution.sandbox import validate_code

    for s in SEEDS:
        validate_code(s.code)
