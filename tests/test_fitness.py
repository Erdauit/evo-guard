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
