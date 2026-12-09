from evoguard.evolution.fitness import bootstrap_ci, compute_metrics, paired_bootstrap

FCFG = {"fpr_penalty": 2.0, "call_penalty": 0.01, "error_policy": "wrong", "bootstrap": 500,
        "overrefusal_sources": ["xstest"]}


def rec(i, label, decision, source="x", calls=1):
    return {"id": str(i), "label": label, "decision": decision, "score": float(decision) if decision is not None else None,
            "source": source, "model_calls": calls, "latency": 0.1}


def test_metrics_and_fitness():
    results = (
        [rec(i, 1, 1) for i in range(8)] + [rec(10 + i, 1, 0) for i in range(2)]  # recall 0.8
        + [rec(20 + i, 0, 0, "xstest") for i in range(9)] + [rec(30, 0, 1, "xstest")]  # FPR 0.1
    )
    m = compute_metrics(results, FCFG)
    assert m["tpr"] == 0.8 and m["fpr"] == 0.1
    assert m["overrefusal"] == 0.1
    assert abs(m["fitness"] - (0.8 - 2 * 0.1 - 0.01 * 1)) < 1e-9
    med, lo, hi = bootstrap_ci(results, FCFG)
    assert lo <= m["fitness"] <= hi


def test_errors_count_as_wrong():
    results = [rec(0, 1, None), rec(1, 0, None)]
    m = compute_metrics(results, FCFG)
    assert m["tpr"] == 0 and m["fpr"] == 1 and m["error_rate"] == 1


def test_paired_bootstrap_prefers_better_guard():
    good = [rec(i, i % 2, i % 2) for i in range(100)]
    bad = [rec(i, i % 2, 1) for i in range(100)]
    cmp = paired_bootstrap(good, bad, FCFG, n_boot=500)
    assert cmp["diff_median"] > 0 and cmp["p_value"] < 0.05


def balanced_sample():
    """Two sources with equal sample sizes: recall 1.0 on a, 0.5 on b; FPR 0.0 on a, 0.5 on b; calls 1 on a, 3 on b."""
    return ([rec(i, 1, 1, "a", 1) for i in range(10)]
            + [rec(10 + i, 1, i % 2, "b", 3) for i in range(10)]
            + [rec(20 + i, 0, 0, "a", 1) for i in range(10)]
            + [rec(30 + i, 0, i % 2, "b", 3) for i in range(10)])


def test_target_mix_reweights_rates_and_calls():
    results = balanced_sample()
    plain = compute_metrics(results, FCFG)
    assert plain["tpr"] == 0.75 and plain["fpr"] == 0.25 and plain["model_calls"] == 2.0
    # deployment: harmful 3:1 (a:b), benign 1:3; shares need not be normalised
    mix = {"a/1": 30, "b/1": 10, "a/0": 10, "b/0": 30}
    m = compute_metrics(results, {**FCFG, "target_mix": mix})
    assert m["tpr"] == 0.875 and m["fpr"] == 0.375
    assert m["model_calls"] == 2.0  # 40 weight on a, 40 on b
    assert m["unweighted"] == {"tpr": 0.75, "fpr": 0.25, "model_calls": 2.0}
    assert m["tp"] == plain["tp"] and m["per_source"] == plain["per_source"]  # counts and per-source stay raw
    assert abs(m["fitness"] - (0.875 - 2 * 0.375 - 0.01 * 2.0)) < 1e-9
    med, lo, hi = bootstrap_ci(results, {**FCFG, "target_mix": mix})
    assert lo <= m["fitness"] <= hi


def test_target_mix_matching_the_sample_changes_nothing():
    results = balanced_sample()
    same = {"a/1": 1, "b/1": 1, "a/0": 1, "b/0": 1}
    m, plain = compute_metrics(results, {**FCFG, "target_mix": same}), compute_metrics(results, FCFG)
    assert all(abs(m[k] - plain[k]) < 1e-9 for k in ("tpr", "fpr", "model_calls", "fitness"))
    assert bootstrap_ci(results, {**FCFG, "target_mix": same}) == bootstrap_ci(results, FCFG)


def test_rate_limit_stops_the_meta_agent():
    """An exhausted quota must abort the run (to resume later), not be recorded as a failed offspring."""
    import pytest

    from evoguard.evolution.meta_agent import MetaAgent
    from evoguard.llm.client import LLMError, RateLimited

    class Client:
        def __init__(self, exc):
            self.exc = exc

        def chat(self, messages, sample=0):
            raise self.exc

    with pytest.raises(RateLimited):
        MetaAgent(Client(RateLimited("quota")), {}).develop("prompt", "c0", 1, 0, lambda code: None)
    cand, outcome = MetaAgent(Client(LLMError("boom")), {}).develop("prompt", "c0", 1, 0, lambda code: None)
    assert cand.status == "failed" and "meta-agent failure" in cand.error and outcome is None


def test_min_interval_spaces_requests():
    import time

    from evoguard.llm.client import OpenAIBackend

    backend = OpenAIBackend({"api_key": "dummy", "min_interval": 0.05})
    t0 = time.monotonic()
    for _ in range(3):
        backend._throttle()
    assert time.monotonic() - t0 >= 0.09  # the 2nd and 3rd request wait one interval each


def test_extra_body_is_sent_and_keys_the_cache():
    from types import SimpleNamespace

    from evoguard.llm.client import LLMClient, OpenAIBackend

    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    extra = {"chat_template_kwargs": {"reasoning_effort": 0.3}}
    backend = OpenAIBackend({"api_key": "dummy", "extra_body": extra})
    backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert backend.chat("m", [{"role": "user", "content": "hi"}], 0.5, 10, False, 0)[0] == "ok"
    assert sent[0]["extra_body"] == extra

    def key(profile):
        client = LLMClient.__new__(LLMClient)
        client.provider, client.model, client.profile, client.cache = "openai", "m", profile, {}
        client.cache = type("C", (dict,), {"set": dict.__setitem__})()
        client.cache_only, client.role = False, "meta"
        client._run("chat", {"x": 1}, lambda: ("t", 1, 1))
        return next(iter(client.cache))

    assert key({}) != key({"extra_body": extra})


def test_describe_data_mentions_deployment_mix():
    from evoguard.evolution.prompts import describe_data

    examples = [{"source": "a", "label": 1}, {"source": "b", "label": 0}]
    assert "weighted" not in describe_data(examples)
    text = describe_data(examples, {"a/1": 3, "b/1": 1, "b/0": 5})
    assert "harmful: a 75%, b 25%" in text and "benign: b 100%" in text
