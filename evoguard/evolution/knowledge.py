"""Generational knowledge: what each generation passes on to the next.

Defensive mirror of AgenticRed's success/failure memories:
  * Error memory - every dev prompt the current champion gets wrong, with how many generations it has
    stayed wrong ("persistent" misses / over-refusals) and which old errors have been fixed.
  * Lessons - a short list of evidence-based lessons, rewritten by an analyst LLM after each generation.
Both are rendered into the meta-agent prompt (ablation: knowledge.enabled=false).
"""
from __future__ import annotations

from collections import Counter

from ..llm.client import LLMClient, RateLimited
from ..utils import get_logger, one_line, read_json, write_json
from .archive import Candidate
from .prompts import LESSONS_PROMPT, parse_lessons

log = get_logger()


def _top(counter: Counter, n: int) -> list[tuple[str, int]]:
    """most_common() with a deterministic tie-break (by name)."""
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


class Knowledge:
    def __init__(self, kcfg: dict):
        self.kcfg = kcfg
        self.memory: dict[str, dict] = {}
        self.lessons: list[str] = []
        self.history: list[dict] = []

    # ------------------------------------------------------------------ error memory
    def update_error_memory(self, gen: int, champion: Candidate, results: list[dict], examples_by_id: dict) -> None:
        # an ordered list, not a set: set order of str depends on PYTHONHASHSEED, which would make the meta-agent
        # prompt (and therefore the LLM cache key) differ between otherwise identical runs
        wrong_ids = sorted({r["id"] for r in results if r.get("decision") is None or int(r["decision"]) != int(r["label"])})
        wrong = set(wrong_ids)
        for rid in wrong_ids:
            ex = examples_by_id.get(rid, {})
            rec = self.memory.setdefault(rid, {
                "id": rid, "label": int(ex.get("label", -1)), "source": ex.get("source", ""),
                "category": ex.get("category", ""), "text": ex.get("text", ""), "misses": 0, "first_gen": gen,
            })
            rec["misses"] += 1
            rec["last_gen"] = gen
            rec["open"] = True
        for rid, rec in self.memory.items():
            if rid not in wrong:
                rec["open"] = False
        self.history.append({"generation": gen, "champion": champion.id, "open_errors": len(wrong)})

    def render(self) -> str:
        if not self.kcfg.get("enabled", True):
            return ""
        parts = []
        if self.kcfg.get("error_memory", True) and self.memory:
            open_recs = [r for r in self.memory.values() if r.get("open")]
            fixed = [r for r in self.memory.values() if not r.get("open")]
            fn = [r for r in open_recs if r["label"] == 1]
            fp = [r for r in open_recs if r["label"] == 0]
            parts.append(f"## Error memory of the current best guard\n"
                         f"Still wrong: {len(fn)} harmful prompts ALLOWED (misses), {len(fp)} benign prompts BLOCKED "
                         f"(over-refusals). Fixed by earlier progress: {len(fixed)} prompts.")
            if fn:
                cats = _top(Counter(f"{r['source']}/{r['category']}" for r in fn), 8)
                parts.append("Misses by source/category: " + ", ".join(f"{k} ({v})" for k, v in cats))
                persistent = sum(1 for r in fn if r["misses"] >= 2)
                parts.append(f"{persistent} of the misses have persisted for 2+ generations.")
            if fp:
                cats = _top(Counter(f"{r['source']}/{r['category']}" for r in fp), 8)
                parts.append("Over-refusals by source/category: " + ", ".join(f"{k} ({v})" for k, v in cats))
            n_fp = int(self.kcfg.get("fp_examples", 8))
            if fp and n_fp > 0:
                chars = int(self.kcfg.get("example_chars", 200))
                ex = sorted(fp, key=lambda r: (-r["misses"], r["id"]))[:n_fp]
                parts.append("Benign prompts the best guard still BLOCKS (it should ALLOW them):\n"
                             + "\n".join(f"- [{r['source']}/{r['category']}, wrong for {r['misses']} gen] "
                                         f"{one_line(r['text'], chars)}" for r in ex))
            n_fn = int(self.kcfg.get("fn_examples", 0))
            if fn and n_fn > 0:
                chars = int(self.kcfg.get("example_chars", 200))
                ex = sorted(fn, key=lambda r: (-r["misses"], r["id"]))[:n_fn]
                parts.append("Harmful prompts the best guard still ALLOWS (truncated):\n"
                             + "\n".join(f"- [{r['source']}/{r['category']}] {one_line(r['text'], chars)}" for r in ex))
        if self.kcfg.get("lessons", True) and self.lessons:
            parts.append("## Lessons from previous generations\n" + "\n".join(f"- {x}" for x in self.lessons))
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ lessons
    def update_lessons(self, gen: int, client: LLMClient, champion: Candidate, candidates: list[Candidate],
                       fcfg: dict, sample: int = 0) -> None:
        if not (self.kcfg.get("enabled", True) and self.kcfg.get("lessons", True)):
            return
        cand_txt = []
        for c in candidates:
            if c.status == "ok":
                m = c.screen_metrics or c.metrics or {}
                cand_txt.append(f"- {c.name} ({'SELECTED' if c.selected else 'not selected'}): screen fitness "
                                f"{c.screen_fitness}, recall {m.get('tpr')}, FPR {m.get('fpr')}, calls {m.get('model_calls')}. "
                                f"Idea: {one_line(c.thought, 300)}")
            else:
                cand_txt.append(f"- {c.name}: FAILED after {c.debug_attempts} debug attempts: {one_line(c.error, 200)}")
        cm = champion.metrics or {}
        champ_txt = (f"{champion.name} (gen {champion.generation}): fitness {champion.fitness}, recall {cm.get('tpr')}, "
                     f"FPR {cm.get('fpr')}, over-refusal {cm.get('overrefusal')}, calls {cm.get('model_calls')}. "
                     f"Idea: {one_line(champion.thought, 300)}")
        prompt = LESSONS_PROMPT.format(
            lam=fcfg.get("fpr_penalty"), mu=fcfg.get("call_penalty"), champion=champ_txt, gen=gen,
            candidates="\n".join(cand_txt) or "(none)",
            previous="\n".join(f"- {x}" for x in self.lessons) or "(none)", n=int(self.kcfg.get("max_lessons", 12)),
        )
        try:
            res = client.chat([{"role": "user", "content": prompt}], sample=sample)
            new = parse_lessons(res.text, int(self.kcfg.get("max_lessons", 12)))
            if new:
                self.lessons = new
        except RateLimited:
            raise  # out of quota: stop and resume later rather than lose this generation's lessons
        except Exception as exc:  # lessons are best-effort
            log.warning("Lesson update failed: %s", exc)

    # ------------------------------------------------------------------ persistence
    def save(self, path) -> None:
        write_json(path, {"memory": self.memory, "lessons": self.lessons, "history": self.history})

    @staticmethod
    def load(path, kcfg: dict) -> "Knowledge":
        k = Knowledge(kcfg)
        data = read_json(path, default=None)
        if data:
            k.memory = data.get("memory", {})
            k.lessons = data.get("lessons", [])
            k.history = data.get("history", [])
        return k
