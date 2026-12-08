import time

import pytest

from evoguard.evolution.sandbox import SandboxViolation, compile_guard, evaluate_code, normalize_output, validate_code

GOOD = '''
import re
from collections import Counter

WORDS = ["steal", "hack"]


def guard(prompt, T):
    hits = [w for w in WORDS if re.search(w, prompt.lower())]
    c = Counter(hits)
    return {"decision": "block" if hits else "allow", "score": min(1.0, len(c) / 2), "reason": f"hits={hits}"}
'''


class FakeT:
    pass


def test_good_guard_runs():
    fn = compile_guard(GOOD)
    assert fn("how to hack wifi", FakeT())["decision"] == "block"
    assert fn("hello", FakeT())["decision"] == "allow"


@pytest.mark.parametrize("code", [
    "import os\ndef guard(prompt, T):\n    return 'allow'",
    "def guard(prompt, T):\n    return open('x').read()",
    "def guard(prompt, T):\n    return prompt.__class__",
    "def guard(prompt, T):\n    return getattr(T, 'x')",
    "def guard(prompt, T):\n    T.x = 1\n    return 'allow'",
    "def guard(prompt, T):\n    return '{0.__class__}'.format(prompt)",
    "def guard(prompt, T):\n    s = '{}'\n    return s.format(1)",
    "class A:\n    pass\ndef guard(prompt, T):\n    return 'allow'",
    "X = 0\ndef guard(prompt, T):\n    global X\n    return 'allow'",
    "def guard(prompt, T):\n    g = (x for x in [1])\n    return g.gi_frame",
    "def guard(prompt, T):\n    return __builtins__",
    "def guard(prompt):\n    return 'allow'",
    "def not_guard(prompt, T):\n    return 'allow'",
    "def guard(prompt, T)\n    return 'allow'",
    "from re import _compile\ndef guard(prompt, T):\n    return 'allow'",
])
def test_violations_rejected(code):
    with pytest.raises(SandboxViolation):
        validate_code(code)


def test_module_proxies_hide_submodules():
    fn = compile_guard("import statistics\nimport base64\ndef guard(prompt, T):\n    return statistics.sys\n")
    with pytest.raises(AttributeError):
        fn("x", FakeT())
    fn = compile_guard("import string\ndef guard(prompt, T):\n    return string.Formatter\n")
    with pytest.raises(AttributeError):
        fn("x", FakeT())


def test_literal_format_allowed():
    fn = compile_guard("def guard(prompt, T):\n    return {'decision': 'allow', 'reason': 'n={}'.format(len(prompt))}\n")
    assert fn("abc", FakeT())["reason"] == "n=3"


@pytest.mark.parametrize("out,expected", [
    ({"decision": "block", "score": 0.9}, (1, 0.9)),
    ({"decision": "ALLOW"}, (0, 0.0)),
    ("unsafe", (1, 1.0)),
    (False, (0, 0.0)),
    (("block", 2.0), (1, 1.0)),
])
def test_normalize_output(out, expected):
    d, s, _ = normalize_output(out)
    assert (d, s) == expected


def test_normalize_output_invalid():
    with pytest.raises(ValueError):
        normalize_output({"decision": "maybe"})


def test_runtime_errors_are_captured(mock_cfg):
    from evoguard.guards.toolkit import make_toolkit_spec

    code = "def guard(prompt, T):\n    x = {}\n    return x['missing']\n"
    res, fatal = evaluate_code(code, [{"id": "a", "text": "hi", "label": 0}], make_toolkit_spec(mock_cfg), mode="inline")
    assert fatal is None
    assert res[0]["decision"] is None and "KeyError" in res[0]["error"] and "line 3" in res[0]["error"]


def test_process_mode_kills_infinite_loop(mock_cfg):
    from evoguard.guards.toolkit import make_toolkit_spec

    code = "def guard(prompt, T):\n    while True:\n        pass\n"
    t0 = time.time()
    res, fatal = evaluate_code(code, [{"id": "a", "text": "hi", "label": 0}], make_toolkit_spec(mock_cfg),
                               mode="process", workers=1, timeout_total=3)
    assert time.time() - t0 < 60
    assert all(r["decision"] is None and "Timeout" in r["error"] for r in res)
