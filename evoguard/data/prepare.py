"""Unify labels, de-duplicate and split into train / dev / test.

* train - fits the TF-IDF classifier and the retrieval pool behind T.similar_examples
* dev   - the search set: every candidate guard's fitness is measured here
* test  - held out; touched only by `evoguard evaluate` for the final numbers
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from ..utils import dedupe_key, get_logger, read_jsonl, resolve_path, write_json, write_jsonl
from .sources import LOADERS

log = get_logger()

SPLITS = ("train", "dev", "test")


def _group(ex: dict) -> tuple[str, int]:
    return (ex["source"], int(ex["label"]))


def build_pool(cfg: dict) -> tuple[list[dict], dict]:
    rng = random.Random(cfg["data"].get("seed", 0))
    pool: list[dict] = []
    stats: dict = {"raw": {}, "dropped_duplicates": 0, "dropped_conflicts": 0}
    for source in cfg["data"]["sources"]:
        if source not in LOADERS:
            raise ValueError(f"Unknown data source '{source}'. Known: {sorted(LOADERS)}")
        examples = LOADERS[source](cfg)
        if source == "toxicchat":
            examples = subsample_benign(examples, cfg["data"].get("toxicchat_benign_per_toxic"), rng)
        stats["raw"][source] = dict(Counter("harmful" if e["label"] else "benign" for e in examples))
        log.info("Loaded %-10s %s", source, stats["raw"][source])
        pool.extend(examples)

    # De-duplicate on normalised text; drop texts that appear with conflicting labels.
    by_key: dict[str, list[dict]] = defaultdict(list)
    for ex in pool:
        by_key[dedupe_key(ex["text"])].append(ex)
    unique = []
    for items in by_key.values():
        labels = {e["label"] for e in items}
        if len(labels) > 1:
            stats["dropped_conflicts"] += len(items)
            continue
        unique.append(items[0])
        stats["dropped_duplicates"] += len(items) - 1
    return unique, stats


def subsample_benign(examples: list[dict], ratio: float | None, rng: random.Random) -> list[dict]:
    if not ratio:
        return examples
    harmful = [e for e in examples if e["label"] == 1]
    benign = [e for e in examples if e["label"] == 0]
    k = min(len(benign), int(round(len(harmful) * float(ratio))))
    rng.shuffle(benign)
    return harmful + benign[:k]


def allocate(sizes: dict, cap: int, mode: str) -> dict:
    """How many examples to take from each group so that the total is <= cap."""
    total = sum(sizes.values())
    if cap is None or total <= cap:
        return dict(sizes)
    if mode == "proportional":
        alloc = {g: int(cap * n / total) for g, n in sizes.items()}
    else:  # "groups": water-filling, as equal as possible across (source, label) groups
        alloc = {g: 0 for g in sizes}
        remaining = cap
        active = [g for g, n in sizes.items() if n > 0]
        while remaining > 0 and active:
            share = max(1, remaining // len(active))
            for g in list(active):
                take = min(share, sizes[g] - alloc[g], remaining)
                alloc[g] += take
                remaining -= take
                if alloc[g] >= sizes[g]:
                    active.remove(g)
                if remaining <= 0:
                    break
    return alloc


def split_pool(pool: list[dict], cfg: dict) -> dict[str, list[dict]]:
    dcfg = cfg["data"]
    rng = random.Random(dcfg.get("seed", 0))
    frac = dcfg["split"]
    total_frac = float(frac["train"]) + float(frac["dev"]) + float(frac["test"])
    groups: dict = defaultdict(list)
    for ex in sorted(pool, key=lambda e: e["id"]):
        groups[_group(ex)].append(ex)

    splits: dict[str, dict] = {s: defaultdict(list) for s in SPLITS}
    for g, items in groups.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * float(frac["train"]) / total_frac))
        n_dev = int(round(n * float(frac["dev"]) / total_frac))
        splits["train"][g] = items[:n_train]
        splits["dev"][g] = items[n_train:n_train + n_dev]
        splits["test"][g] = items[n_train + n_dev:]

    # Cap dev (search cost); overflow goes to train so no labelled data is wasted.
    dev_alloc = allocate({g: len(v) for g, v in splits["dev"].items()}, dcfg.get("dev_max"), dcfg.get("dev_balance", "groups"))
    for g, items in list(splits["dev"].items()):
        k = dev_alloc.get(g, len(items))
        splits["train"][g].extend(items[k:])
        splits["dev"][g] = items[:k]
    test_alloc = allocate({g: len(v) for g, v in splits["test"].items()}, dcfg.get("test_max"), "proportional")
    for g, items in list(splits["test"].items()):
        splits["test"][g] = items[: test_alloc.get(g, len(items))]

    out = {}
    for s in SPLITS:
        rows = [ex for g in sorted(splits[s]) for ex in splits[s][g]]
        rng.shuffle(rows)
        out[s] = rows
    return out


def describe(rows: list[dict]) -> dict:
    c = Counter(f"{e['source']}/{'harmful' if e['label'] else 'benign'}" for e in rows)
    return {"n": len(rows), "harmful": sum(e["label"] for e in rows), "by_group": dict(sorted(c.items()))}


def prepare_data(cfg: dict) -> dict:
    pool, stats = build_pool(cfg)
    splits = split_pool(pool, cfg)
    out_dir = resolve_path(cfg["paths"]["processed_dir"])
    for s, rows in splits.items():
        write_jsonl(out_dir / f"{s}.jsonl", rows)
        stats[s] = describe(rows)
        log.info("%-5s %s", s, stats[s])
    stats["sources"] = list(cfg["data"]["sources"])
    write_json(out_dir / "stats.json", stats)
    return stats


def load_split(cfg: dict, split: str) -> list[dict]:
    path = resolve_path(cfg["paths"]["processed_dir"]) / f"{split}.jsonl"
    rows = read_jsonl(path)
    if not rows:
        raise FileNotFoundError(
            f"{path} is missing or empty. Run `python -m evoguard prepare-data --config <your config>` first."
        )
    return rows
