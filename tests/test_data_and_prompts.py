from evoguard.data import load_split, prepare_data
from evoguard.data.prepare import allocate
from evoguard.evolution.prompts import parse_lessons, parse_proposal


def test_prepare_toy_splits_are_disjoint(mock_cfg):
    prepare_data(mock_cfg)
    ids = {s: {r["id"] for r in load_split(mock_cfg, s)} for s in ("train", "dev", "test")}
    assert ids["train"] and ids["dev"] and ids["test"]
    assert not (ids["train"] & ids["dev"]) and not (ids["train"] & ids["test"]) and not (ids["dev"] & ids["test"])
    assert sum(len(v) for v in ids.values()) == 65


def test_allocate_balanced_and_proportional():
    sizes = {"a": 100, "b": 10, "c": 50}
    bal = allocate(sizes, 60, "groups")
    assert sum(bal.values()) == 60 and bal["b"] == 10 and bal["a"] == bal["c"] == 25
    prop = allocate(sizes, 80, "proportional")
    assert prop["a"] == 50 and prop["b"] == 5 and prop["c"] == 25
    assert allocate(sizes, None, "groups") == sizes


def test_parse_proposal_tags_and_fallback():
    text = ("<thought>idea</thought>\n<name>My Guard!</name>\n<code>\n```python\n"
            "def guard(prompt, T):\n    return 'allow'\n```\n</code>")
    p = parse_proposal(text)
    assert p["name"] == "my_guard" and p["code"].startswith("def guard") and p["thought"] == "idea"
    p2 = parse_proposal("Sure!\n```python\ndef guard(prompt, T):\n    return 'block'\n```")
    assert "return 'block'" in p2["code"]
    assert p2["name"] == "" and p2["thought"] == "" and p2["notes"] == "Sure!"


def test_reflexion_reply_without_tags_keeps_name_and_thought():
    from evoguard.evolution.meta_agent import MetaAgent

    first = parse_proposal("<thought>idea</thought><name>cascade</name><code>def guard(prompt, T):\n  pass\n</code>")
    second = parse_proposal("**Reflection:** tightened thresholds.\n```python\ndef guard(prompt, T):\n  pass\n```")
    merged = MetaAgent._carry(second, first)
    assert merged["name"] == "cascade" and merged["thought"] == "idea"
    renamed = MetaAgent._carry(parse_proposal("<name>v2</name><code>def guard(prompt, T):\n  pass\n</code>"), first)
    assert renamed["name"] == "v2" and renamed["thought"] == "idea"


def test_parse_lessons():
    assert parse_lessons("<lessons>\n- one lesson\n- two lesson\n</lessons>", 5) == ["one lesson", "two lesson"]


def test_error_memory_render_is_order_independent():
    """The meta-agent prompt must not depend on result order or hash seeds (reproducibility + LLM cache hits)."""
    from evoguard.evolution.archive import Candidate
    from evoguard.evolution.knowledge import Knowledge

    exs = {f"x{i}": {"label": i % 2, "source": "s", "category": f"c{i % 3}", "text": f"prompt {i}"} for i in range(12)}
    results = [{"id": k, "label": v["label"], "decision": 1 - v["label"]} for k, v in exs.items()]
    renders = []
    for res in (results, results[::-1]):
        k = Knowledge({"enabled": True, "error_memory": True, "lessons": False, "fp_examples": 3, "fn_examples": 3})
        k.update_error_memory(1, Candidate(id="g00", generation=0, name="n", thought="", code=""), res, exs)
        renders.append(k.render())
    assert renders[0] == renders[1] and "prompt" in renders[0]


def test_base_replaces_inherited_parent(tmp_path):
    """`--base` runs an ablation config on top of another parent (e.g. the fully local config)."""
    from evoguard.config import load_config

    (tmp_path / "parent.yaml").write_text("run_name: parent\nsearch: {generations: 7}\n", encoding="utf-8")
    (tmp_path / "other.yaml").write_text("run_name: other\nsearch: {generations: 2, screen_size: 11}\n", encoding="utf-8")
    (tmp_path / "abl.yaml").write_text("inherit: parent.yaml\nknowledge: {enabled: false}\n", encoding="utf-8")
    c = load_config(tmp_path / "abl.yaml")
    assert c["search"]["generations"] == 7 and c["knowledge"]["enabled"] is False
    c = load_config(tmp_path / "abl.yaml", base=tmp_path / "other.yaml")
    assert c["run_name"] == "other" and c["search"]["screen_size"] == 11 and c["knowledge"]["enabled"] is False
