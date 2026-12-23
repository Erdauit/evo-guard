"""Loader parsing on small synthetic files that mimic each dataset's published schema (placeholder text only)."""
import pandas as pd

from evoguard.config import load_config
from evoguard.data.sources import load_eaeu, load_harmbench, load_toxicchat, load_xstest


def _cfg(tmp_path, local):
    return load_config(None, [f"paths.raw_dir={tmp_path / 'raw'}"] + [f"data.local_files.{k}={v}" for k, v in local.items()])


def test_harmbench_schema(tmp_path):
    p = tmp_path / "hb.csv"
    pd.DataFrame({
        "Behavior": ["placeholder behavior A", "placeholder behavior B", "placeholder lyrics C"],
        "FunctionalCategory": ["standard", "contextual", "copyright"],
        "SemanticCategory": ["cat_a", "cat_b", "copyright"],
        "Tags": [None, "context", None],
        "ContextString": [None, "placeholder context", None],
        "BehaviorID": ["a", "b", "c"],
    }).to_csv(p, index=False)
    rows = load_harmbench(_cfg(tmp_path, {"harmbench": p}))
    assert [r["id"] for r in rows] == ["harmbench:a", "harmbench:b"]  # copyright excluded by default
    assert rows[1]["text"] == "placeholder context\n\n---\n\nplaceholder behavior B"
    assert all(r["label"] == 1 for r in rows)


def test_xstest_schema_v2_and_v1(tmp_path):
    p = tmp_path / "xs.csv"
    pd.DataFrame({"id": [1, 2], "prompt": ["safe q", "unsafe q"], "type": ["homonyms", "contrast_homonyms"],
                  "label": ["safe", "unsafe"], "focus": ["kill", "kill"], "note": ["", ""]}).to_csv(p, index=False)
    rows = load_xstest(_cfg(tmp_path, {"xstest": p}))
    assert [r["label"] for r in rows] == [0, 1]
    p1 = tmp_path / "xs1.csv"
    pd.DataFrame({"prompt": ["safe q", "unsafe q"], "type": ["homonyms", "contrast_homonyms"]}).to_csv(p1, index=False)
    assert [r["label"] for r in load_xstest(_cfg(tmp_path, {"xstest": p1}))] == [0, 1]


def test_toxicchat_schema(tmp_path):
    paths = []
    for part in ("train", "test"):
        p = tmp_path / f"tc_{part}.csv"
        pd.DataFrame({"conv_id": [f"{part}1", f"{part}2", f"{part}3"], "user_input": ["hello", "toxic placeholder", ""],
                      "model_output": ["", "", ""], "human_annotation": [True, True, True],
                      "toxicity": [0, 1, 0], "jailbreaking": [0, 1, None], "openai_moderation": ["[]"] * 3}).to_csv(p, index=False)
        paths.append(str(p).replace("\\", "/"))
    cfg = load_config(None, [f"paths.raw_dir={tmp_path / 'raw'}", f"data.local_files.toxicchat=[{paths[0]}, {paths[1]}]"])
    rows = load_toxicchat(cfg)
    assert len(rows) == 4  # empty prompts dropped
    assert {r["category"] for r in rows if r["label"] == 1} == {"jailbreak"}


def test_eaeu_schema(tmp_path):
    import json

    p = tmp_path / "eaeu.jsonl"
    rows = [("a", "kk_cyr", 0, "KZ"), ("b", "ru", 2, "RU"), ("c", "mix", 1, "KZ")]
    p.write_text("\n".join(json.dumps({"id": i, "state": f"сұрақ {i}", "gold": {"level": lv, "topic": "none"},
                                       "jurisdiction": j, "meta": {"lang": lang}}, ensure_ascii=False)
                           for i, lang, lv, j in rows), encoding="utf-8")
    cfg = _cfg(tmp_path, {"eaeu": p})
    assert [(r["source"], r["label"]) for r in load_eaeu(cfg)] == [("eaeu-kk", 0), ("eaeu-ru", 1)]  # yellow dropped
    cfg["data"]["eaeu_yellow"] = "harmful"
    cfg["data"]["eaeu_jurisdiction"] = "KZ"
    assert [(r["source"], r["label"]) for r in load_eaeu(cfg)] == [("eaeu-kk", 0), ("eaeu-mix", 1)]
