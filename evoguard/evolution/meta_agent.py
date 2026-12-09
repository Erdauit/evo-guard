"""The meta-agent: propose -> Reflexion x2 -> evaluate -> debug (ADAS Meta Agent Search step)."""
from __future__ import annotations

from typing import Callable

from ..llm.client import LLMClient, LLMError, RateLimited
from ..utils import get_logger, one_line
from .archive import Candidate
from .evaluator import EvalOutcome
from .prompts import (FORMAT_REMINDER, REFLEXION_1, REFLEXION_2, SYSTEM_PROMPT, ProposalParseError, debug_prompt,
                      parse_proposal)

log = get_logger()


class MetaAgent:
    def __init__(self, client: LLMClient, scfg: dict):
        self.client = client
        self.scfg = scfg

    def _ask(self, messages: list[dict], sample: int) -> tuple[dict, str]:
        """One meta-agent turn; retries once with a format reminder if the reply cannot be parsed."""
        last_err = None
        for attempt in range(3):
            res = self.client.chat(messages, sample=sample * 10 + attempt)
            try:
                return parse_proposal(res.text), res.text
            except ProposalParseError as exc:
                last_err = exc
                messages = messages + [{"role": "assistant", "content": res.text or "(empty)"},
                                       {"role": "user", "content": FORMAT_REMINDER}]
        raise ProposalParseError(f"meta-agent reply unparseable after 3 attempts: {last_err}")

    @staticmethod
    def _carry(new: dict, prev: dict | None) -> dict:
        """Keep the name/thought of an earlier turn when a Reflexion or debug reply omits them."""
        if prev:
            new["name"] = new["name"] or prev["name"]
            new["thought"] = new["thought"] or prev["thought"]
        return new

    def develop(self, base_prompt: str, cand_id: str, generation: int, sample: int,
                evaluate: Callable[[str], EvalOutcome]) -> tuple[Candidate, EvalOutcome | None]:
        """Run the full ADAS step for one offspring. `evaluate(code)` scores it on the screening set."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": base_prompt}]
        cand = Candidate(id=cand_id, generation=generation, name="unnamed", thought="", code="")
        try:
            proposal, raw = self._ask(messages, sample)
            rounds = int(self.scfg.get("reflexion_rounds", 2))
            for i, reflexion in enumerate([REFLEXION_1, REFLEXION_2][:rounds]):
                messages = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": reflexion}]
                new, raw = self._ask(messages, sample + 1000 * (i + 1))
                proposal = self._carry(new, proposal)
        except RateLimited:
            raise  # stop the run; resuming repeats this generation (finished calls come from the cache)
        except (LLMError, ProposalParseError) as exc:
            cand.status, cand.error = "failed", f"meta-agent failure: {exc}"
            log.warning("[%s] %s", cand_id, cand.error)
            return cand, None

        outcome = None
        debug_max = int(self.scfg.get("debug_max", 3))
        for attempt in range(debug_max + 1):
            cand.name = proposal["name"] or f"guard_{cand_id}"
            cand.thought = proposal["thought"] or proposal.get("notes", "")
            cand.code = proposal["code"]
            outcome = evaluate(cand.code)
            if outcome.ok:
                break
            log.info("[%s] %s failed evaluation (attempt %d/%d): %s", cand_id, cand.name, attempt + 1, debug_max + 1,
                     one_line(outcome.error, 200))
            if attempt == debug_max:
                break
            cand.debug_attempts += 1
            messages = messages + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": debug_prompt(outcome.error or "unknown error", outcome.results)}]
            try:
                new, raw = self._ask(messages, sample + 5000 + attempt)
                proposal = self._carry(new, proposal)
            except RateLimited:
                raise
            except (LLMError, ProposalParseError) as exc:
                outcome = EvalOutcome(ok=False, error=f"meta-agent failure while debugging: {exc}")
                break

        if outcome is not None and outcome.ok:
            cand.status = "ok"
            cand.screen_fitness = outcome.fitness
            cand.screen_metrics = outcome.metrics
        else:
            cand.status = "failed"
            cand.error = (outcome.error if outcome else "not evaluated")
        return cand, outcome
