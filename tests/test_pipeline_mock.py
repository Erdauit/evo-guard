"""End-to-end offline run: data -> classifier -> seeds -> 2 generations -> test eval -> report."""
from evoguard.analysis.report import make_report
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
    assert (report.parent / "fitness_by_generation.png").exists()
    assert (report.parent / "pareto_dev.png").exists()


def test_seed_guards_pass_sandbox():
    from evoguard.evolution.sandbox import validate_code

    for s in SEEDS:
        validate_code(s.code)
