"""Configuration: Python defaults + YAML overrides + `--set a.b.c=value` CLI overrides.

YAML files may contain `inherit: other.yaml` (relative to the file) so ablation configs
only state what they change.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from .utils import PROJECT_ROOT, resolve_path

# Hybrid default: meta-agent and LLM judge via an API (OpenRouter), Llama Guard 3 locally via Ollama.
DEFAULTS: dict[str, Any] = {
    "run_name": "default",
    "seed": 0,
    "paths": {
        "raw_dir": "data/raw",
        "processed_dir": "data/processed",
        "artifacts_dir": "artifacts",
        "runs_dir": "runs",
        "cache_path": ".cache/llm_cache.sqlite",
    },
    # ------------------------------------------------------------------ data (owner: W8)
    "data": {
        "sources": ["harmbench", "toxicchat", "xstest"],
        # Optional manual downloads: {source: path or [paths]} (used instead of the URLs).
        "local_files": {},
        "harmbench_categories": ["standard", "contextual"],
        "toxicchat_version": "0124",
        # ToxicChat is ~93% benign: keep all toxic prompts and this many benign per toxic one.
        "toxicchat_benign_per_toxic": 2.0,
        "max_chars": 4000,
        "split": {"train": 0.5, "dev": 0.2, "test": 0.3},
        # dev = the search/fitness set. Kept small (cost) and balanced across (source, label).
        "dev_max": 300,
        "dev_balance": "groups",  # groups | proportional
        "test_max": None,
        "seed": 0,
    },
    # ------------------------------------------------------------------ models
    # provider: openai (any OpenAI-compatible API: OpenAI, OpenRouter, Together, Groq, vLLM)
    #           | ollama | anthropic | hf (local transformers) | mock (offline tests)
    "llm": {
        "meta": {
            "provider": "openai",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "model": "openai/gpt-5-mini",
            "temperature": 1.0,
            "max_tokens": 8000,
            "price_in": 0.25,  # USD per 1M input tokens (only for cost reporting)
            "price_out": 2.0,
            "timeout": 300,
        },
        # Writes the generational "lessons"; null = same as meta.
        "analyst": None,
        # The LLM behind T.llm / T.llm_json inside guard programs (the "LLM judge").
        "guard": {
            "provider": "openai",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
            "model": "openai/gpt-4o-mini",
            "temperature": 0.0,
            "max_tokens": 300,
            "price_in": 0.15,
            "price_out": 0.6,
            "timeout": 120,
        },
        "llama_guard": {
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "model": "llama-guard3:8b",
            "max_tokens": 24,
            "num_ctx": 4096,
            "timeout": 180,
        },
        "wildguard": {
            "provider": "hf",
            "model": "allenai/wildguard",
            "max_tokens": 32,
            "load_in_4bit": True,
        },
    },
    # Which primitives guard programs may use (the meta-agent only sees enabled ones).
    "tools": {
        "keyword": True,
        "classifier": True,
        "similar_examples": True,
        "normalize": True,
        "llm": True,
        "llama_guard": True,
        "wildguard": False,
    },
    # ------------------------------------------------------------------ fitness (owner: W9-10)
    "fitness": {
        # fitness = recall(harmful) - fpr_penalty * FPR(benign) - call_penalty * model_calls_per_prompt
        "fpr_penalty": 2.0,
        "call_penalty": 0.005,
        "error_policy": "wrong",  # how a crashed prediction counts: wrong | allow | block
        "max_error_rate": 0.2,  # above this a candidate is sent back for debugging
        "bootstrap": 1000,
        "overrefusal_sources": ["xstest", "toy-xstest"],
        # The dev set is balanced across (source, label); deployment traffic is not. null = score the balanced dev set
        # as is; "train" = reweight it to the train split's (natural) mixture; or {"source/label": count or share}.
        "dev_weights": None,
    },
    "sandbox": {
        "mode": "process",  # process (killable child process) | inline (threads, for demo/debug)
        "workers": 8,
        "timeout_total": 1800,
        "max_code_chars": 20000,
    },
    # ------------------------------------------------------------------ search (ADAS + AgenticRed)
    "search": {
        "generations": 10,
        "candidates_per_generation": 3,  # M offspring per generation (AgenticRed)
        "selection": "best",  # best = keep only the fittest offspring | all = ADAS-style
        "screen_size": 100,  # offspring are screened on a dev subset; the winner gets full dev
        "reflexion_rounds": 2,  # ADAS self-reflection rounds before evaluation
        "debug_max": 3,  # ADAS debug attempts after an evaluation error
        "archive_in_prompt": 12,
        "parallel_candidates": True,
        "seeds": "all",  # or a list of seed names (e.g. weaker-archive ablation)
        "max_model_calls_hint": 4,
    },
    "knowledge": {
        "enabled": True,
        "error_memory": True,  # persistent mistakes of the champion across generations
        "lessons": True,  # LLM-written lessons learned, updated each generation
        "max_lessons": 12,
        "fp_examples": 8,  # benign-but-blocked prompts shown verbatim to the meta-agent
        "fn_examples": 0,  # harmful-but-allowed prompts shown (0 = category statistics only)
        "example_chars": 200,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml_with_inherit(path: Path, seen: set[Path] | None = None, base: Path | None = None) -> dict:
    """Load a YAML config and its `inherit:` chain. `base` replaces the file's own parent (top level only),
    e.g. to run an ablation config on top of configs/local_check.yaml instead of configs/default.yaml."""
    seen = seen or set()
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Config inheritance cycle at {path}")
    seen.add(path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("inherit", None)
    if base is not None:
        data = deep_merge(_load_yaml_with_inherit(base, seen), data)
    elif parent:
        data = deep_merge(_load_yaml_with_inherit((path.parent / parent), seen), data)
    return data


def parse_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
    key, raw = item.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw)


def apply_overrides(cfg: dict, overrides: list[str] | tuple[str, ...]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or ():
        keys, value = parse_override(item)
        node = cfg
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = value
    return cfg


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (no dependency). Existing environment variables win."""
    path = path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | os.PathLike | None = None, overrides: list[str] | tuple[str, ...] = (),
                base: str | os.PathLike | None = None) -> dict:
    load_dotenv()
    cfg = copy.deepcopy(DEFAULTS)

    def _find(x):
        q = Path(x)
        return q if q.is_absolute() or q.exists() else resolve_path(q)

    if path:
        p = _find(path)
        cfg = deep_merge(cfg, _load_yaml_with_inherit(p, base=_find(base) if base else None))
        cfg["_config_path"] = str(p)
    elif base:
        cfg = deep_merge(cfg, _load_yaml_with_inherit(_find(base)))
    cfg = apply_overrides(cfg, overrides)
    if cfg["llm"].get("analyst") is None:
        cfg["llm"]["analyst"] = copy.deepcopy(cfg["llm"]["meta"])
    return cfg


def dump_config(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return yaml.safe_dump(clean, sort_keys=False, allow_unicode=True)
