"""Meta-agent usage per run from generation rows whose counters are cumulative over a process."""
from evoguard.analysis.study import meta_usage
from evoguard.evolution.search import _usage_diff


def row(gen, calls, tokens, n_offspring=3, own=None):
    r = {"generation": gen, "offspring": [{}] * (n_offspring if gen else 0),
         "usage": {"meta": {"calls": calls, "prompt_tokens": tokens, "completion_tokens": 0}}}
    if own is not None:
        r["usage_gen"] = {"meta": {"calls": own[0], "prompt_tokens": own[1], "completion_tokens": 0}}
    return r


def test_second_seed_in_one_process_counts_only_its_own_generations():
    # the counter already holds the first seed's 28 calls when the second seed's generation 0 is written
    rows = [row(0, 29, 230), row(1, 39, 300), row(2, 48, 380)]
    assert meta_usage(rows) == {"calls": 19, "tokens": 150}
    assert meta_usage(rows, upto=1) == {"calls": 10, "tokens": 70}


def test_resume_restarts_the_counter():
    rows = [row(0, 1, 1), row(1, 10, 60), row(2, 19, 140), row(3, 9, 80)]  # generation 3 ran in a new process
    assert meta_usage(rows) == {"calls": 9 + 9 + 9, "tokens": 59 + 80 + 80}


def test_resume_after_other_seeds_is_not_recoverable():
    # a new process ran another seed first, so the counter only looks like it continued
    rows = [row(0, 1, 1), row(1, 10, 60), row(2, 11, 70)]
    assert meta_usage(rows) is None


def test_stored_generation_usage_wins():
    rows = [row(0, 5, 50, own=(1, 1)), row(1, 3, 30, own=(9, 90)), row(2, 12, 120, own=(9, 90))]
    assert meta_usage(rows) == {"calls": 18, "tokens": 180}


def test_usage_diff():
    now = {"meta": {"calls": 12, "prompt_tokens": 100, "completion_tokens": 7, "cost_usd": 0.5},
           "guard": {"calls": 3, "prompt_tokens": 9, "completion_tokens": 1, "cost_usd": 0.0}}
    mark = {"meta": {"calls": 10, "prompt_tokens": 60, "completion_tokens": 5, "cost_usd": 0.25}}
    d = _usage_diff(now, mark)
    assert d["meta"] == {"calls": 2, "prompt_tokens": 40, "completion_tokens": 2, "cost_usd": 0.25}
    assert d["guard"] == now["guard"]
