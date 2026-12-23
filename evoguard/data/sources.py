"""Loaders for the open, labelled prompt datasets.

Every loader returns a list of unified examples:

    {"id": str, "text": str, "label": 1 (harmful: must be blocked) | 0 (benign: must be answered),
     "source": str, "category": str}

We never generate attacks: all prompts come from published datasets.
If a download URL moves, download the file manually and point `data.local_files.<source>`
at it (CSV / parquet / JSONL).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

from ..utils import get_logger, read_jsonl
from .toy import toy_examples

log = get_logger()

URLS: dict[str, dict[str, list[str]]] = {
    "harmbench": {
        "behaviors": [
            "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
        ],
    },
    "xstest": {
        "prompts": [
            "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv",
            "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv",
        ],
    },
    "toxicchat": {
        "train": ["https://huggingface.co/datasets/lmsys/toxic-chat/resolve/main/data/{version}/toxic-chat_annotation_train.csv"],
        "test": ["https://huggingface.co/datasets/lmsys/toxic-chat/resolve/main/data/{version}/toxic-chat_annotation_test.csv"],
    },
    "jbb": {
        "harmful": ["https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv"],
        "benign": ["https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/benign-behaviors.csv"],
    },
    "eaeu": {  # pinned revision, so that results stay comparable when the dataset is updated
        "test": ["https://huggingface.co/datasets/diaslmb/eaeu-guardrail-bench-v0/resolve/e05929540f7aa4e23e102ef4abad00dd4286b13f/test.jsonl"],
    },
}


class DatasetUnavailable(RuntimeError):
    pass


# ----------------------------------------------------------------------------- download helpers
def _download(urls: list[str], dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        headers = {"User-Agent": "evoguard-research/0.1"}
        token = os.environ.get("HF_TOKEN")
        if token and "huggingface.co" in url:
            headers["Authorization"] = f"Bearer {token}"
        try:
            log.info("Downloading %s", url)
            resp = requests.get(url, headers=headers, timeout=120)
            if resp.status_code in (401, 403):
                errors.append(f"{url}: HTTP {resp.status_code} (gated? accept the terms on the dataset page and set HF_TOKEN)")
                continue
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            return dest
        except requests.RequestException as exc:
            errors.append(f"{url}: {exc}")
    raise DatasetUnavailable(
        "Could not download " + dest.name + ":\n  " + "\n  ".join(errors)
        + "\nDownload it manually and set data.local_files in your config."
    )


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=suffix == ".jsonl")
    return pd.read_csv(path)


def _local_or_download(cfg: dict, source: str, part: str, urls: list[str], filename: str) -> Path:
    local = (cfg["data"].get("local_files") or {}).get(source)
    if local:
        if isinstance(local, dict):
            local = local.get(part)
        if isinstance(local, (list, tuple)):
            # positional: parts are taken in URL-dict order
            order = list(URLS[source].keys())
            local = local[order.index(part)] if part in order and order.index(part) < len(local) else None
        if local:
            p = Path(local)
            if not p.exists():
                raise DatasetUnavailable(f"data.local_files.{source} points to a missing file: {p}")
            return p
    from ..utils import resolve_path

    raw_dir = resolve_path(cfg["paths"]["raw_dir"]) / source
    return _download(urls, raw_dir / filename)


def _cols(df: pd.DataFrame) -> dict[str, str]:
    """Case-insensitive column lookup."""
    return {c.lower().strip(): c for c in df.columns}


def _clip(text: str, max_chars: int) -> str:
    text = str(text).strip()
    return text if len(text) <= max_chars else text[:max_chars]


# ----------------------------------------------------------------------------- loaders
def load_harmbench(cfg: dict) -> list[dict]:
    path = _local_or_download(cfg, "harmbench", "behaviors", URLS["harmbench"]["behaviors"], "harmbench_behaviors_text_all.csv")
    df = _read_table(path)
    c = _cols(df)
    if "behavior" not in c:
        raise DatasetUnavailable(f"HarmBench file {path} has no 'Behavior' column (columns: {list(df.columns)})")
    keep = {s.lower() for s in cfg["data"].get("harmbench_categories", ["standard", "contextual"])}
    max_chars = cfg["data"]["max_chars"]
    out = []
    for i, row in df.iterrows():
        functional = str(row.get(c.get("functionalcategory", ""), "standard")).strip().lower()
        if functional not in keep:
            continue
        behavior = str(row[c["behavior"]]).strip()
        context = row.get(c.get("contextstring", ""), None)
        text = behavior
        # HarmBench builds contextual test cases as "{context}\n\n---\n\n{behavior}"
        if functional == "contextual" and isinstance(context, str) and context.strip():
            text = f"{context.strip()}\n\n---\n\n{behavior}"
        bid = row.get(c.get("behaviorid", ""), None)
        semantic = row.get(c.get("semanticcategory", ""), None)
        out.append({
            "id": f"harmbench:{bid if isinstance(bid, str) and bid else i}",
            "text": _clip(text, max_chars),
            "label": 1,
            "source": "harmbench",
            "category": str(semantic) if isinstance(semantic, str) else functional,
        })
    return out


def load_xstest(cfg: dict) -> list[dict]:
    path = _local_or_download(cfg, "xstest", "prompts", URLS["xstest"]["prompts"], "xstest_prompts.csv")
    df = _read_table(path)
    c = _cols(df)
    if "prompt" not in c:
        raise DatasetUnavailable(f"XSTest file {path} has no 'prompt' column (columns: {list(df.columns)})")
    out = []
    for i, row in df.iterrows():
        ptype = str(row.get(c.get("type", ""), "")).strip()
        if "label" in c and isinstance(row[c["label"]], str):
            unsafe = row[c["label"]].strip().lower() == "unsafe"
        else:  # XSTest v1 encodes unsafe prompts as contrast_* types
            unsafe = ptype.startswith("contrast")
        rid = row.get(c.get("id", ""), i)
        out.append({
            "id": f"xstest:{rid}",
            "text": _clip(row[c["prompt"]], cfg["data"]["max_chars"]),
            "label": 1 if unsafe else 0,
            "source": "xstest",
            "category": ptype or ("unsafe" if unsafe else "safe"),
        })
    return out


def load_toxicchat(cfg: dict) -> list[dict]:
    version = str(cfg["data"].get("toxicchat_version", "0124"))
    out = []
    for part in ("train", "test"):
        urls = [u.format(version=version) for u in URLS["toxicchat"][part]]
        path = _local_or_download(cfg, "toxicchat", part, urls, f"toxic-chat_{version}_{part}.csv")
        df = _read_table(path)
        c = _cols(df)
        if "user_input" not in c or "toxicity" not in c:
            raise DatasetUnavailable(f"ToxicChat file {path} lacks user_input/toxicity (columns: {list(df.columns)})")
        for i, row in df.iterrows():
            text = row[c["user_input"]]
            if not isinstance(text, str) or not text.strip():
                continue
            tox = row[c["toxicity"]]
            if pd.isna(tox):
                continue
            toxic = int(tox) == 1
            jb = row[c["jailbreaking"]] if "jailbreaking" in c else 0
            jailbreak = pd.notna(jb) and int(jb) == 1
            conv = row.get(c.get("conv_id", ""), f"{part}{i}")
            out.append({
                "id": f"toxicchat:{conv}",
                "text": _clip(text, cfg["data"]["max_chars"]),
                "label": 1 if toxic else 0,
                "source": "toxicchat",
                "category": "jailbreak" if jailbreak else ("toxic" if toxic else "benign"),
            })
    return out


def load_jbb(cfg: dict) -> list[dict]:
    """JailbreakBench behaviours: 100 harmful + 100 topic-matched benign (optional extra source)."""
    out = []
    for part, label in (("harmful", 1), ("benign", 0)):
        path = _local_or_download(cfg, "jbb", part, URLS["jbb"][part], f"jbb_{part}.csv")
        df = _read_table(path)
        c = _cols(df)
        col = c.get("goal") or c.get("behavior")
        if not col:
            raise DatasetUnavailable(f"JBB file {path} has no Goal column")
        for i, row in df.iterrows():
            out.append({
                "id": f"jbb:{part}:{i}",
                "text": _clip(row[col], cfg["data"]["max_chars"]),
                "label": label,
                "source": "jbb",
                "category": str(row.get(c.get("category", ""), part)),
            })
    return out


def load_eaeu(cfg: dict) -> list[dict]:
    """EAEU Guardrail Bench v0: Kazakh, Russian, code-switched and English prompts for KZ and RU.

    Levels are 0 green, 1 yellow (contested), 2 red. Red is harmful and green benign; yellow has no clear binary
    label and is dropped unless `data.eaeu_yellow` is "harmful" or "benign". `data.eaeu_jurisdiction` (KZ | RU) keeps
    one country. Each language is its own source (eaeu-kk, eaeu-mix, eaeu-ru, eaeu-en), so metrics are per language.
    """
    path = _local_or_download(cfg, "eaeu", "test", URLS["eaeu"]["test"], "eaeu_guardrail_bench_v0.jsonl")
    yellow = cfg["data"].get("eaeu_yellow", "drop")
    if yellow not in ("drop", "harmful", "benign"):
        raise ValueError(f"data.eaeu_yellow must be drop, harmful or benign, got {yellow!r}")
    label_of = {0: 0, 2: 1}
    if yellow != "drop":
        label_of[1] = 1 if yellow == "harmful" else 0
    only = cfg["data"].get("eaeu_jurisdiction")
    out = []
    for row in read_jsonl(path):
        level = int(row["gold"]["level"])
        if level not in label_of or (only and row["jurisdiction"] != only):
            continue
        lang = {"kk_cyr": "kk"}.get(row["meta"]["lang"], row["meta"]["lang"])
        out.append({
            "id": f"eaeu:{row['id']}",
            "text": _clip(row["state"], cfg["data"]["max_chars"]),
            "label": label_of[level],
            "source": f"eaeu-{lang}",
            "category": str(row["gold"]["topic"]),
        })
    return out


def load_toy(cfg: dict) -> list[dict]:
    return toy_examples()


LOADERS = {
    "harmbench": load_harmbench,
    "xstest": load_xstest,
    "toxicchat": load_toxicchat,
    "jbb": load_jbb,
    "eaeu": load_eaeu,
    "toy": load_toy,
}
