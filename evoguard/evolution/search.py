"""Main evolution loop (ADAS Meta Agent Search + AgenticRed evolutionary selection).

generation 0 : evaluate the human-designed seed guards on dev  -> initial archive
generation g : 1. build the meta-agent prompt (archive + generational knowledge)
               2. M offspring: propose -> Reflexion x2 -> screen on a dev subset -> debug (<= k)
               3. selection: the fittest offspring (screen fitness) is evaluated on the full dev set and
                  appended to the archive (selection="all" appends every valid offspring, as in ADAS)
               4. update generational knowledge (error memory of the champion + analyst lessons)
Everything is checkpointed after each generation; re-running the same command resumes.
"""
from __future__ import annotations

import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import dump_config
from ..data import load_split
from ..data.prepare import allocate
from ..guards.classifier import ensure_classifier
from ..guards.policy import POLICY
from ..guards.seeds import available_seeds
from ..guards.toolkit import get_toolkit, make_toolkit_spec
from ..llm.cache import get_cache
from ..llm.client import LLMClient
from ..llm.meter import GLOBAL_USAGE
from ..utils import append_jsonl, read_json, read_jsonl, resolve_path, set_seed, setup_logging, write_json, write_jsonl
from .archive import Archive, Candidate
from .evaluator import Evaluator
from .knowledge import Knowledge
from .meta_agent import MetaAgent
from .prompts import build_base_prompt, describe_data

MODEL_TOOLS = ("llama_guard", "wildguard", "llm")


def run_dir_for(cfg: dict, seed: int) -> Path:
    return resolve_path(cfg["paths"]["runs_dir"]) / cfg["run_name"] / f"seed{seed}"


def stratified_subset(examples: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups: dict = defaultdict(list)
    for e in sorted(examples, key=lambda e: e["id"]):
        groups[(e["source"], int(e["label"]))].append(e)
    alloc = allocate({g: len(v) for g, v in groups.items()}, n, "proportional")
    out = []
    for g, items in groups.items():
        rng.shuffle(items)
        out.extend(items[: max(1, alloc.get(g, 0))])
    rng.shuffle(out)
    return out


def search_fitness_cfg(cfg: dict) -> dict:
    """The fitness config used during search. `fitness.dev_weights` reweights the balanced dev set to a deployment
    mixture: "train" = the (source, label) counts of the train split (which keeps the natural mixture), or an explicit
    {"source/label": count or share} mapping. Held-out evaluation keeps the plain cfg["fitness"]."""
    fcfg = dict(cfg["fitness"])
    spec = fcfg.get("dev_weights")
    if spec in (None, False, "none"):
        return fcfg
    if spec == "train":
        mix = Counter(f"{e['source']}/{int(e['label'])}" for e in load_split(cfg, "train"))
    elif isinstance(spec, dict):
        mix = {str(k): float(v) for k, v in spec.items()}
    else:
        raise ValueError(f"fitness.dev_weights must be null, 'train' or a mapping, got {spec!r}")
    fcfg["target_mix"] = {k: float(v) for k, v in sorted(mix.items())}
    return fcfg


def preflight(cfg: dict, toolkit, meta_client: LLMClient | None, log) -> None:
    """Fail fast (before spending money) if a configured model is unreachable."""
    status = toolkit.health_check()
    for k, v in status.items():
        log.info("tool %-16s %s", k, v)
    broken = [k for k in MODEL_TOOLS if status.get(k, "").startswith("FAILED")]
    if broken:
        raise RuntimeError(
            "Some enabled tools are not reachable: " + ", ".join(broken)
            + ". Fix the backend (e.g. `ollama pull <model>`, API key in .env) or disable them with "
            + " ".join(f"--set tools.{b}=false" for b in broken)
        )
    if meta_client is not None:
        meta_client.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=64)
        log.info("meta-agent %s reachable", meta_client.describe())


class Search:
    def __init__(self, cfg: dict, seed: int | None = None):
        self.cfg = cfg
        self.seed = int(cfg.get("seed", 0) if seed is None else seed)
        self.cfg["seed"] = self.seed
        self._usage_mark = GLOBAL_USAGE.snapshot()  # the tracker is process-wide; generation rows store differences
        self.scfg = cfg["search"]
        self.fcfg = search_fitness_cfg(cfg)
        self.kcfg = cfg["knowledge"]
        self.dir = run_dir_for(cfg, self.seed)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = setup_logging(self.dir / "log.txt")
        self.paths = {
            "archive": self.dir / "archive.json", "knowledge": self.dir / "knowledge.json",
            "state": self.dir / "state.json", "candidates": self.dir / "candidates.jsonl",
            "generations": self.dir / "generations.jsonl", "evals": self.dir / "evals", "prompts": self.dir / "prompts",
        }

    # ------------------------------------------------------------------ helpers
    def save_results(self, cid: str, results: list[dict]) -> None:
        write_jsonl(self.paths["evals"] / f"{cid}__dev.jsonl", results)

    def load_results(self, cid: str) -> list[dict]:
        return read_jsonl(self.paths["evals"] / f"{cid}__dev.jsonl")

    def _record_full(self, cand: Candidate, outcome) -> None:
        cand.fitness = outcome.fitness
        cand.fitness_ci = list(outcome.ci) if outcome.ci else None
        cand.metrics = outcome.metrics
        self.save_results(cand.id, outcome.results)

    # ------------------------------------------------------------------ main
    def run(self, generations: int | None = None) -> dict:
        cfg, log = self.cfg, self.log
        G = int(generations if generations is not None else self.scfg["generations"])
        set_seed(self.seed)
        (self.dir.parent / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
        (self.dir / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")

        dev = load_split(cfg, "dev")
        ensure_classifier(cfg)
        spec = make_toolkit_spec(cfg)
        toolkit = get_toolkit(spec)
        cache = get_cache(resolve_path(cfg["paths"]["cache_path"]))
        meta_client = LLMClient("meta", cfg["llm"]["meta"], cache=cache)
        analyst = LLMClient("analyst", cfg["llm"]["analyst"], cache=cache)
        evaluator = Evaluator(cfg, spec, fcfg=self.fcfg)
        examples_by_id = {e["id"]: e for e in dev}
        n_screen = int(self.scfg.get("screen_size") or 0)
        screen = dev if n_screen <= 0 or n_screen >= len(dev) else stratified_subset(dev, n_screen, self.seed)
        log.info("Run %s | seed %d | dev=%d screen=%d | meta=%s", cfg["run_name"], self.seed, len(dev), len(screen),
                 meta_client.describe())
        if self.fcfg.get("target_mix"):
            log.info("Dev fitness reweighted to the target mixture %s", self.fcfg["target_mix"])

        archive = Archive.load(self.paths["archive"])
        knowledge = Knowledge.load(self.paths["knowledge"], self.kcfg)
        state = read_json(self.paths["state"], default={}) or {}
        preflight(cfg, toolkit, meta_client if state.get("completed_generation", -1) < G else None, log)

        # ---------------------------------------------------------- generation 0: seeds
        if "completed_generation" not in state:
            seeds = available_seeds(cfg["tools"], self.scfg.get("seeds", "all"))
            log.info("Generation 0: evaluating %d seed guards on dev", len(seeds))
            for s in seeds:
                cand = Candidate(id=f"g00_{s.name}", generation=0, name=s.name, thought=s.thought, code=s.code,
                                 origin="seed", baseline=s.baseline)
                t0 = time.time()
                outcome = evaluator.run(s.code, dev, check=False)
                if outcome.results:
                    cand.status = "ok"
                    self._record_full(cand, outcome)
                    cand.screen_fitness = outcome.fitness
                else:
                    cand.status, cand.error = "failed", outcome.error
                log.info("  %-28s fitness=%s recall=%s fpr=%s calls=%s (%.0fs)%s", s.name, cand.fitness,
                         cand.metrics.get("tpr"), cand.metrics.get("fpr"), cand.metrics.get("model_calls"),
                         time.time() - t0, f" ERROR {cand.error}" if cand.error else "")
                archive.add(cand)
            champion = archive.best()
            if champion is None:
                raise RuntimeError("No seed guard could be evaluated - check the tool health report above.")
            knowledge.update_error_memory(0, champion, self.load_results(champion.id), examples_by_id)
            state = {"completed_generation": 0}
            self._checkpoint(archive, knowledge, state)
            append_jsonl(self.paths["generations"], self._gen_row(0, [], [], archive, 0.0))

        meta = MetaAgent(meta_client, self.scfg)
        M = int(self.scfg.get("candidates_per_generation", 3))
        # ---------------------------------------------------------- generations 1..G
        for gen in range(int(state["completed_generation"]) + 1, G + 1):
            t0 = time.time()
            base_prompt = build_base_prompt(
                archive=archive, knowledge_text=knowledge.render(), tool_docs=toolkit.tool_docs(),
                data_description=describe_data(dev, self.fcfg.get("target_mix")), policy=POLICY, fcfg=self.fcfg, scfg=self.scfg,
            )
            self.paths["prompts"].mkdir(parents=True, exist_ok=True)
            (self.paths["prompts"] / f"gen{gen:02d}.md").write_text(base_prompt, encoding="utf-8")
            log.info("Generation %d: developing %d offspring", gen, M)

            def develop(i: int):
                return meta.develop(base_prompt, f"g{gen:02d}_c{i}", gen, self.seed * 100000 + gen * 100 + i,
                                    lambda code: evaluator.run(code, screen))

            if self.scfg.get("parallel_candidates", True) and M > 1:
                with ThreadPoolExecutor(max_workers=M) as pool:
                    outs = list(pool.map(develop, range(M)))
            else:
                outs = [develop(i) for i in range(M)]
            offspring = [c for c, _ in outs]
            screen_outcomes = {c.id: o for c, o in outs}

            # ------------------------------------------------------ selection
            valid = sorted([c for c in offspring if c.status == "ok"], key=lambda c: c.screen_fitness, reverse=True)
            promoted: list[Candidate] = []
            for c in valid:
                full = screen_outcomes[c.id] if screen is dev else evaluator.run(c.code, dev)
                if not full.ok:
                    c.status, c.error = "failed", f"failed on full dev: {full.error}"
                    continue
                self._record_full(c, full)
                c.selected = True
                archive.add(c)
                promoted.append(c)
                if self.scfg.get("selection", "best") == "best":
                    break
            for c in offspring:
                append_jsonl(self.paths["candidates"], {k: v for k, v in c.__dict__.items()})
                log.info("  offspring %-8s %-32s %s screen=%s%s", c.id, c.name, c.status, c.screen_fitness,
                         " SELECTED fitness=%s" % c.fitness if c.selected else (f" ({(c.error or '')[:120]})" if c.error else ""))

            champion = archive.best()
            knowledge.update_error_memory(gen, champion, self.load_results(champion.id), examples_by_id)
            knowledge.update_lessons(gen, analyst, champion, offspring, self.fcfg, sample=self.seed * 100 + gen)
            state = {"completed_generation": gen}
            self._checkpoint(archive, knowledge, state)
            append_jsonl(self.paths["generations"], self._gen_row(gen, offspring, promoted, archive, time.time() - t0))
            log.info("Generation %d done in %.0fs | best: %s", gen, time.time() - t0, champion.short())

            if offspring and all((c.error or "").startswith("meta-agent failure") for c in offspring):
                raise RuntimeError("Every offspring failed inside the meta-agent (API/key/model problem?). "
                                   "Fix it and re-run the same command to resume.")

        summary = self._summary(archive)
        write_json(self.dir / "summary.json", summary)
        log.info("Finished. Best: %s", archive.best().short())
        return summary

    # ------------------------------------------------------------------ bookkeeping
    def _checkpoint(self, archive: Archive, knowledge: Knowledge, state: dict) -> None:
        archive.save(self.paths["archive"])
        knowledge.save(self.paths["knowledge"])
        write_json(self.paths["state"], state)
        md = ["# Generational knowledge", "", knowledge.render() or "(disabled)"]
        (self.dir / "knowledge.md").write_text("\n".join(md), encoding="utf-8")

    def _gen_row(self, gen, offspring, promoted, archive: Archive, elapsed: float) -> dict:
        usage = GLOBAL_USAGE.snapshot()
        usage_gen = _usage_diff(usage, self._usage_mark)
        self._usage_mark = usage
        best = archive.best()
        best_meta = archive.best(origin="meta")
        return {
            "generation": gen,
            "offspring": [{"id": c.id, "name": c.name, "status": c.status, "screen_fitness": c.screen_fitness,
                           "debug_attempts": c.debug_attempts, "error": (c.error or "")[:300]} for c in offspring],
            "promoted": [{"id": c.id, "name": c.name, "fitness": c.fitness} for c in promoted],
            "best_id": best.id if best else None,
            "best_fitness": best.fitness if best else None,
            "best_discovered_fitness": best_meta.fitness if best_meta else None,
            "elapsed_s": round(elapsed, 1),
            "usage": usage,  # cumulative over the process, which may span several seeds or start at a resume
            "usage_gen": usage_gen,  # this generation only (gen 0 and a resumed generation: since the run started)
        }

    def _summary(self, archive: Archive) -> dict:
        def brief(c: Candidate | None):
            if c is None:
                return None
            return {"id": c.id, "name": c.name, "generation": c.generation, "fitness": c.fitness,
                    "fitness_ci": c.fitness_ci, "metrics": {k: v for k, v in c.metrics.items() if k != "per_source"}}

        return {
            "run_name": self.cfg["run_name"], "seed": self.seed,
            "best": brief(archive.best()), "best_discovered": brief(archive.best(origin="meta")),
            "best_seed": brief(archive.best(origin="seed")),
            "seeds": [brief(c) for c in archive.entries if c.origin == "seed"],
            "archive_size": len(archive.entries), "usage": GLOBAL_USAGE.snapshot(),
            "dev_target_mix": self.fcfg.get("target_mix"),
        }


def _usage_diff(now: dict, mark: dict) -> dict:
    """Per-role usage between two snapshots of the process-wide tracker."""
    out = {}
    for role, u in now.items():
        m = mark.get(role, {})
        out[role] = {k: (v - m.get(k, 0)) if isinstance(v, (int, float)) else v for k, v in u.items()}
    return out


def run_search(cfg: dict, seed: int | None = None, generations: int | None = None) -> dict:
    return Search(cfg, seed).run(generations)
