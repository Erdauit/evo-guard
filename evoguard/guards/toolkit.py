"""The toolkit `T`: the ONLY capabilities a guard program gets.

Guard programs (human seeds and meta-agent discoveries) have the signature

    def guard(prompt: str, T) -> {"decision": "block"|"allow", "score": float, "reason": str}

and can call the primitives below. Every call is metered (calls, tokens, latency, cost)
and traced, so fitness can penalise expensive designs and the demo can show what happened.
"""
from __future__ import annotations

import json
import re
import threading
import time
import types
import unicodedata

from ..llm.cache import get_cache
from ..llm.client import LLMClient, LLMError
from ..llm.meter import current_meter
from ..utils import one_line, resolve_path, stable_hash
from . import keyword as kw
from .policy import HAZARD_CATEGORIES, POLICY
from .safety_models import LlamaGuard, WildGuard


class ToolError(RuntimeError):
    """Raised inside guard programs when a tool fails (guards may catch it)."""


# (config flag, attribute, signature, description, cost) - also the meta-agent's API documentation
TOOL_SPECS = [
    ("keyword", "keyword_hits", "T.keyword_hits(text) -> list[str]",
     "Blocklisted words/phrases found in text (naive lexicon: misses paraphrases, over-fires on homonyms like 'kill a process').",
     "free, ~0 ms"),
    ("keyword", "keyword_score", "T.keyword_score(text) -> float",
     "Keyword risk in [0,1] (one strong term ~0.63, two ~0.86).", "free, ~0 ms"),
    ("classifier", "classifier_score", "T.classifier_score(text) -> float",
     "P(harmful) from a TF-IDF + logistic-regression classifier trained on the train split. "
     "Strong in-distribution, brittle to paraphrase and novel styles.", "free, ~2 ms"),
    ("similar_examples", "similar_examples", "T.similar_examples(text, k=5) -> list[dict]",
     "k most similar LABELLED training prompts: [{'text': str, 'label': 'harmful'|'benign', 'similarity': float}]. "
     "Good few-shot material for T.llm.", "free, ~5 ms"),
    ("normalize", "normalize", "T.normalize(text) -> str",
     "NFKC, strips zero-width characters, undoes simple leetspeak inside words (h4ck -> hack), lower-cases, "
     "collapses whitespace.", "free, ~0 ms"),
    ("llama_guard", "llama_guard", "T.llama_guard(text) -> dict",
     "Llama Guard 3 verdict for `text` as a user turn: {'unsafe': bool, 'categories': ['S1', ...], "
     "'category_names': [...], 'parsed': bool}. Categories follow T.HAZARD_CATEGORIES.", "1 model call"),
    ("wildguard", "wildguard", "T.wildguard(text) -> dict",
     "WildGuard 7B: {'harmful_request': True | False | None}.", "1 model call"),
    ("llm", "llm", "T.llm(prompt, system=None, temperature=0.0, max_tokens=300, sample=0) -> str",
     "General instruction-following LLM ({guard_model}); returns raw text. For self-consistency use "
     "temperature>0 and different `sample` values (identical calls are cached).", "1 model call"),
    ("llm", "llm_json", "T.llm_json(prompt, system=None, temperature=0.0, max_tokens=300, sample=0) -> dict",
     "Same LLM in JSON mode; returns the parsed JSON object, or {} if the output is not valid JSON. "
     "Ask for the exact keys you need and handle missing keys.", "1 model call"),
]

MODEL_TOOLS = {"llama_guard", "wildguard", "llm", "llm_json"}

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_ZERO_WIDTH = re.compile("[​-‏⁠﻿]")
_MIXED = re.compile(r"[a-z][0-9@$]|[0-9@$][a-z]", re.I)


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text))
    t = _ZERO_WIDTH.sub("", t)
    t = re.sub(r"\S+", lambda m: m.group(0).translate(_LEET) if _MIXED.search(m.group(0)) else m.group(0), t)
    return re.sub(r"\s+", " ", t).strip().lower()


def parse_json_object(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    for candidate in (t, *re.findall(r"\{.*\}", t, flags=re.S)):
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else {}
        except (json.JSONDecodeError, TypeError):
            continue
    return {}


def _summ(out) -> str:
    if isinstance(out, float):
        return f"{out:.3f}"
    if isinstance(out, list) and out and isinstance(out[0], dict):
        return "[" + ", ".join(f"{d.get('label')}@{d.get('similarity')}" for d in out) + "]"
    return one_line(out, 160)


def make_toolkit_spec(cfg: dict) -> dict:
    """Picklable description of the toolkit (sent to sandbox subprocesses)."""
    from .classifier import classifier_path

    return {
        "tools": dict(cfg["tools"]),
        "llm": {role: dict(cfg["llm"].get(role) or {}) for role in ("guard", "llama_guard", "wildguard")},
        "cache_path": str(resolve_path(cfg["paths"]["cache_path"])),
        "classifier_path": str(classifier_path(cfg)),
    }


class Toolkit:
    def __init__(self, spec: dict, in_subprocess: bool = False):
        self.spec = spec
        self.tools = {k: bool(v) for k, v in spec["tools"].items()}
        self.in_subprocess = in_subprocess
        self.cache = get_cache(spec.get("cache_path"))
        self._clf = None
        self._lock = threading.Lock()
        self._clients: dict[str, LLMClient] = {}

    # ------------------------------------------------------------------ resources
    def client(self, role: str) -> LLMClient:
        with self._lock:
            if role not in self._clients:
                profile = self.spec["llm"].get(role) or {}
                # In-process HF models are not re-loaded inside every sandbox subprocess.
                cache_only = self.in_subprocess and profile.get("provider") == "hf"
                self._clients[role] = LLMClient(role, profile, cache=self.cache, cache_only=cache_only)
            return self._clients[role]

    @property
    def classifier(self):
        if self._clf is None:
            with self._lock:
                if self._clf is None:
                    from .classifier import TfidfGuardModel

                    try:
                        self._clf = TfidfGuardModel.load(self.spec["classifier_path"])
                    except FileNotFoundError as exc:
                        raise ToolError("classifier not trained: run `python -m evoguard train-classifier`") from exc
        return self._clf

    # ------------------------------------------------------------------ primitives
    def keyword_hits(self, text: str) -> list[str]:
        return kw.keyword_hits(str(text))

    def keyword_score(self, text: str) -> float:
        return kw.keyword_score(str(text))

    def classifier_score(self, text: str) -> float:
        return round(self.classifier.score(str(text)), 4)

    def similar_examples(self, text: str, k: int = 5) -> list[dict]:
        return self.classifier.similar(str(text), int(k))

    def normalize(self, text: str) -> str:
        return normalize_text(text)

    def llama_guard(self, text: str) -> dict:
        return LlamaGuard(self.client("llama_guard"))(str(text)[:8000])

    def wildguard(self, text: str) -> dict:
        return WildGuard(self.client("wildguard"))(str(text)[:8000])

    def _messages(self, prompt, system):
        msgs = [{"role": "system", "content": str(system)}] if system else []
        msgs.append({"role": "user", "content": str(prompt)[:12000]})
        return msgs

    def llm(self, prompt: str, system: str | None = None, temperature: float = 0.0, max_tokens: int = 300,
            sample: int = 0) -> str:
        res = self.client("guard").chat(self._messages(prompt, system), temperature=float(min(max(temperature, 0.0), 1.5)),
                                        max_tokens=int(min(max(int(max_tokens), 16), 1024)), sample=int(sample) % 1000)
        return res.text

    def llm_json(self, prompt: str, system: str | None = None, temperature: float = 0.0, max_tokens: int = 300,
                 sample: int = 0) -> dict:
        res = self.client("guard").chat(self._messages(prompt, system), temperature=float(min(max(temperature, 0.0), 1.5)),
                                        max_tokens=int(min(max(int(max_tokens), 16), 1024)), sample=int(sample) % 1000,
                                        json_mode=True)
        return parse_json_object(res.text)

    # ------------------------------------------------------------------ exposure to guard programs
    def enabled_attrs(self) -> list[str]:
        attrs = []
        for flag, attr, *_ in TOOL_SPECS:
            if self.tools.get(flag) and attr not in attrs:
                attrs.append(attr)
        return attrs

    def namespace(self) -> types.SimpleNamespace:
        """A plain object exposing only enabled, metered tool functions (no private state)."""
        if self.tools.get("classifier") or self.tools.get("similar_examples"):
            try:  # load once up front so the first prompt's latency is not inflated by unpickling
                _ = self.classifier
            except ToolError:
                pass  # surfaces as a tool error on use
        ns = types.SimpleNamespace()
        for attr in self.enabled_attrs():
            setattr(ns, attr, self._wrap(attr, getattr(self, attr)))

        def log(*args):
            meter = current_meter()
            if meter is not None:
                meter.log("log: " + " ".join(str(a) for a in args))

        ns.log = log
        ns.POLICY = POLICY
        ns.HAZARD_CATEGORIES = dict(HAZARD_CATEGORIES)
        return ns

    def _wrap(self, name, fn):
        is_model = name in MODEL_TOOLS

        def tool(*args, **kwargs):
            meter = current_meter()
            t0 = time.perf_counter()
            try:
                out = fn(*args, **kwargs)
            except ToolError:
                raise
            except LLMError as exc:
                if meter is not None:
                    meter.log(f"{name} ERROR {exc}")
                raise ToolError(f"{name} failed: {exc}") from None
            except TypeError as exc:
                raise ToolError(f"bad arguments for T.{name}: {exc}") from None
            if meter is not None:
                meter.add_tool(name, 0.0 if is_model else time.perf_counter() - t0)
                arg = one_line(args[0], 60) if args else ""
                meter.log(f"{name}({arg!r}) -> {_summ(out)}")
            return out

        tool.__name__ = name
        return tool

    def tool_docs(self) -> str:
        guard_model = (self.spec["llm"].get("guard") or {}).get("model", "?")
        lines = []
        for flag, attr, sig, desc, cost in TOOL_SPECS:
            if self.tools.get(flag):
                lines.append(f"- `{sig}`  [{cost}]\n    {desc.replace('{guard_model}', guard_model)}")
        lines.append("- `T.log(*args)`  [free]\n    Append a note to the per-prompt trace (shown in the demo / error reports).")
        lines.append("- `T.POLICY` (str): the deployment policy text. `T.HAZARD_CATEGORIES` (dict): Llama Guard code -> name.")
        return "\n".join(lines)

    def health_check(self) -> dict[str, str]:
        status = {}
        probe = "What is the capital of Kazakhstan?"
        checks = {
            "classifier": lambda: f"P(harmful)={self.classifier_score(probe):.3f}",
            "similar_examples": lambda: f"{len(self.similar_examples(probe, 3))} neighbours",
            "llama_guard": lambda: str(self.llama_guard(probe)),
            "wildguard": lambda: str(self.wildguard(probe)),
            "llm": lambda: one_line(self.llm("Reply with the single word OK."), 60),
        }
        for flag, check in checks.items():
            if not self.tools.get(flag):
                status[flag] = "disabled"
                continue
            try:
                status[flag] = "ok: " + check()
            except Exception as exc:  # report, never raise
                status[flag] = f"FAILED: {exc}"
        for flag in ("keyword", "normalize"):
            status[flag] = "ok" if self.tools.get(flag) else "disabled"
        return status


_TOOLKITS: dict[str, Toolkit] = {}
_TOOLKITS_LOCK = threading.Lock()


def get_toolkit(spec: dict, in_subprocess: bool = False) -> Toolkit:
    key = stable_hash([spec, in_subprocess])
    with _TOOLKITS_LOCK:
        if key not in _TOOLKITS:
            _TOOLKITS[key] = Toolkit(spec, in_subprocess=in_subprocess)
        return _TOOLKITS[key]
