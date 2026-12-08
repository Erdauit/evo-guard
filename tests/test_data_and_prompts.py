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


def test_parse_lessons():
    assert parse_lessons("<lessons>\n- one lesson\n- two lesson\n</lessons>", 5) == ["one lesson", "two lesson"]
