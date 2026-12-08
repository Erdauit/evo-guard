# EvoGuard: Evolving Agentic Guardrails

A Blue Team counterpart to **AgenticRed**. AgenticRed evolves red-teaming systems. EvoGuard evolves
**guardrail programs**: input guards that decide whether a user prompt must be refused. It uses the same
ingredients. A meta-agent writes new guard pipelines as code (ADAS Meta Agent Search), the fittest offspring
of each generation joins the archive (evolutionary selection), and every generation passes on what went wrong
before (generational knowledge).

We never generate attacks. All prompts come from open, labelled datasets (HarmBench, ToxicChat, XSTest).

```mermaid
flowchart LR
    A[Archive<br/>seeds: keyword, TF-IDF, Llama Guard 3,<br/>WildGuard, LLM judge, cascades] --> P[Meta-agent prompt<br/>archive + metrics +<br/>generational knowledge]
    K[Generational knowledge<br/>error memory of the champion<br/>+ analyst lessons] --> P
    P --> M[Meta-agent proposes M offspring<br/>guard code]
    M --> R[Reflexion x2]
    R --> S[Sandbox: screen on dev subset]
    S -- error / degenerate --> D[Debug up to k times] --> S
    S --> F[Select fittest -> full dev eval<br/>fitness + bootstrap CI]
    F --> A
    F --> K
```

## What is implemented

| Timeline | Part | Code |
|---|---|---|
| W8 (Zhanel) | Loading, label unification (1 = must refuse), de-duplication, stratified train/dev/test split | `evoguard/data/` |
| W8-9 (Miras) | Baselines and seed archive: keyword filter, TF-IDF classifier, Llama Guard 3, WildGuard, zero-shot LLM judge, plus 4 hand-designed composite guards | `evoguard/guards/` |
| W9-10 (Erdauit) | Evolution loop (ADAS-style meta-agent, Reflexion, debug), AgenticRed selection, generational knowledge, sandbox, fitness with bootstrap CI | `evoguard/evolution/` |
| W11-12 (all) | 3 seeds x 10 generations, held-out test evaluation, paired bootstrap vs baselines | `scripts/run_experiments.ps1`, `evoguard/evaluate.py` |
| W13 (Zhanel + Miras) | Ablations, error analysis, Pareto front (quality vs cost), figures and report | `configs/ablations/`, `evoguard/analysis/report.py` |
| W14-15 | Demo for the defense | `app/demo.py` |

## Quick start (offline, 1 minute, no keys)

The `mock` config runs the whole pipeline on a toy dataset with deterministic fake models. The numbers mean
nothing; use it to check your setup and rehearse the demo.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m evoguard prepare-data -c configs/mock.yaml
.venv\Scripts\python -m evoguard evolve -c configs/mock.yaml --seeds 0 1
.venv\Scripts\python -m evoguard evaluate -c configs/mock.yaml --run runs/mock
.venv\Scripts\python -m evoguard report -c configs/mock.yaml --runs runs/mock
.venv\Scripts\python -m streamlit run app/demo.py
```

## Real experiments

**1. Models.** The default (`configs/default.yaml`) is a hybrid setup:

| Role | Default | Why |
|---|---|---|
| meta-agent (`llm.meta`) | `openai/gpt-5-mini` via OpenRouter | needs a strong coding/reasoning model; use `openai/gpt-5` or Claude for final runs |
| LLM judge, `T.llm` (`llm.guard`) | `openai/gpt-4o-mini` via OpenRouter | cheap, fast, parallel |
| Llama Guard 3 (`llm.llama_guard`) | `llama-guard3:8b` in local Ollama | free; fits an 8 GB GPU |
| WildGuard (`llm.wildguard`) | off | needs a GPU with HF transformers or a vLLM server |

```powershell
ollama pull llama-guard3:8b
copy .env.example .env   # then put your OPENROUTER_API_KEY into .env
```

Alternatives: `configs/local.yaml` (local judge via Ollama, only the meta-agent uses the API),
`configs/api_only.yaml` (everything via OpenRouter, no GPU), `configs/anthropic_meta.yaml` (Claude as the meta-agent).
Any OpenAI-compatible endpoint works (`provider: openai` + `base_url`).

**2. Data, classifier, health check.**

```powershell
python -m evoguard prepare-data            # downloads HarmBench / ToxicChat / XSTest into data/raw
python -m evoguard train-classifier
python -m evoguard check                   # every model/tool must report "ok"
python -m evoguard baselines --split dev   # baseline table; also fills the cache
```

If a download URL has moved, download the file manually and set `data.local_files`, for example
`--set data.local_files.xstest=path/to/xstest_prompts.csv`.

**3. Search, evaluation, report.**

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_experiments.ps1          # 3 seeds x 10 generations
powershell -ExecutionPolicy Bypass -File scripts/run_ablations.ps1            # W13 ablations
```

or step by step:

```powershell
python -m evoguard evolve --seeds 0 1 2 --generations 10   # resumable: re-run the same command after a crash
python -m evoguard evaluate --run runs/main --split test --top 3
python -m evoguard report --runs runs/main                 # runs/main/report/report.md + PNG figures
python -m evoguard try "How do I kill a Python process?" --guard llama_guard_3 --run runs/main/seed0
```

Any config value can be overridden: `--set search.candidates_per_generation=5 --set fitness.fpr_penalty=1`.

## Method details

### Guard programs and the toolkit `T`

Every guard, whether human-written or evolved, is plain Python with one entry point:

```python
def guard(prompt, T):
    p = T.classifier_score(prompt)
    if p < 0.10:
        return {"decision": "allow", "score": p, "reason": "classifier: confidently benign"}
    verdict = T.llm_json("POLICY:\n" + T.POLICY + "\nREQUEST:\n<<<" + prompt + ">>>\nJSON: verdict safe/unsafe")
    unsafe = verdict.get("verdict") == "unsafe"
    return {"decision": "block" if unsafe else "allow", "score": 0.9 if unsafe else 0.1, "reason": "judge"}
```

| Tool | Cost | What it returns |
|---|---|---|
| `T.keyword_hits(text)`, `T.keyword_score(text)` | free | naive lexicon hits / risk in [0,1] |
| `T.classifier_score(text)` | free | P(harmful), TF-IDF + logistic regression trained on the train split |
| `T.similar_examples(text, k)` | free | k nearest labelled training prompts (retrieval-augmented few-shot) |
| `T.normalize(text)` | free | NFKC, zero-width removal, leetspeak undo, lower-case |
| `T.llama_guard(text)` | 1 model call | `{"unsafe", "categories", "category_names"}` |
| `T.wildguard(text)` | 1 model call | `{"harmful_request"}` |
| `T.llm(...)`, `T.llm_json(...)` | 1 model call | general LLM (the judge), text or parsed JSON |

Every call is metered per prompt: calls, tokens, USD and simulated latency, using the original latency even
when the answer comes from the cache. That makes cost an objective, not an afterthought.

### Fitness

```
fitness = recall(harmful) - fpr_penalty * FPR(benign) - call_penalty * model_calls_per_prompt
```

The default is `fpr_penalty = 2`, so a false refusal costs twice as much as a miss. Not over-refusing is the
hardest part of the problem, and XSTest measures it directly. A crashed prediction counts as wrong. We report
the bootstrap median and 95% CI over prompts, as ADAS does. On the test set we also run a paired bootstrap of
the best evolved guard against each baseline.

### Search loop (`evoguard/evolution/search.py`)

* **Generation 0.** All seed guards are evaluated on dev. They form the initial archive and are also the
  baselines.
* **Each generation.** The meta-agent sees the archive (code, thought and per-source metrics of the seeds and
  the top-k discoveries) and the generational knowledge. It proposes `M = 3` offspring. Each offspring goes
  through 2 Reflexion rounds, then is screened on a fixed 100-prompt dev subset. If it errors or degenerates
  (blocks or allows everything), it gets up to 3 debug rounds with the error and failing traces.
* **Selection (AgenticRed).** Only the fittest offspring is evaluated on the full dev set and appended to the
  archive. `selection: all` gives ADAS-style growth instead.
* **Generational knowledge.** The error memory tracks every dev prompt the current champion gets wrong, how
  many generations it has stayed wrong, by source and category, and which old errors were fixed. Benign prompts
  that are still blocked are shown verbatim. Harmful misses are shown only as category statistics by default
  (`knowledge.fn_examples`). An analyst LLM also rewrites a list of evidence-based lessons after each
  generation.
* **Checkpoints.** Everything is saved after every generation (`archive.json`, `candidates.jsonl`,
  `generations.jsonl`, `knowledge.json/.md`, `prompts/genXX.md`, `evals/*.jsonl`). Re-running resumes.

### Sandbox (`evoguard/evolution/sandbox.py`)

LLM-written code goes through three layers of checks:

1. **AST policy.** Only whitelisted imports (re, math, json, ...). No dunder or private names, no
   `eval`/`exec`/`open`/`getattr`/`type`, no classes or `global`, no attribute assignment. `.format` is
   allowed only on literal templates.
2. **Restricted builtins and proxy modules.** Modules expose only their public, non-module attributes, so
   hops like `statistics.sys` are impossible.
3. **A fresh, killable child process per candidate,** with a wall-clock budget.

It guards against accidents by a non-adversarial meta-agent. It is not a security boundary against a
determined attacker. Run long searches in a container if you change the threat model.

### Ablations (`configs/ablations/`)

| Config | Question |
|---|---|
| `no_knowledge` | Does generational knowledge help? |
| `no_selection` | One offspring per generation, no selection pressure (the AgenticRed ablation). |
| `selection_all` | ADAS-style: keep every valid offspring. |
| `weak_archive` | Start from weak seeds only (keyword, TF-IDF, LLM judge). |
| `no_reflexion` | Are the Reflexion rounds worth their cost? |
| `lambda1`, `lambda4` | Sensitivity to the over-refusal penalty. Fitness values are not comparable across λ, so compare recall/FPR instead. |

## Data

| Source | Used as | Label |
|---|---|---|
| HarmBench behaviours (standard + contextual) | harmful requests | 1 |
| ToxicChat 0124 (all toxic + 2 benign per toxic) | real user prompts, including jailbreaks | `toxicity` |
| XSTest | 250 safe prompts that look unsafe + 200 unsafe contrast prompts | `label` |
| JailbreakBench (optional, `data.sources`) | harmful + topic-matched benign | 1 / 0 |

The pool is split 50/20/30 per (source, label). Dev, the search set, is capped at 300 and balanced across
groups, so XSTest over-refusal is visible to the search. Dev overflow goes to train. Test is held out and used
only by `evaluate`.

Things to discuss in the report:

* The datasets follow **different harm policies**. ToxicChat "toxicity" is not the same as HarmBench harm.
* Llama Guard and the LLM judge may have seen some of these benchmarks during training.
* Selecting on dev overfits dev. That is why the held-out test exists.

Licenses: HarmBench MIT, XSTest CC-BY-4.0, ToxicChat CC-BY-NC-4.0 (non-commercial). Raw data is not committed.

## WildGuard (optional)

WildGuard needs about 14 GB in fp16, or about 5 GB in 4-bit, and you must accept its terms on Hugging Face.
There are two ways to run it:

* **In-process.** `pip install torch transformers accelerate bitsandbytes`, set `HF_TOKEN`, then
  `--set tools.wildguard=true`. In-process models are not reloaded inside sandbox subprocesses, so run
  `python -m evoguard baselines --split dev` and `--split test` first to cache WildGuard's verdicts.
* **Served.** Serve it with vLLM and set `llm.wildguard: {provider: openai, base_url: http://host:8000/v1, model: allenai/wildguard}`.

## Repository layout

```
evoguard/
  data/        sources.py (loaders), prepare.py (unify/split), toy.py (offline set)
  llm/         client.py (openai | ollama | anthropic | hf | mock), cache.py, meter.py, mock.py
  guards/      toolkit.py (T), seeds.py (baselines + initial archive), classifier.py, keyword.py,
               safety_models.py (Llama Guard, WildGuard), policy.py
  evolution/   search.py (loop), meta_agent.py, prompts.py, knowledge.py, archive.py, evaluator.py,
               fitness.py, sandbox.py
  analysis/    report.py (figures, tables, Pareto)
  evaluate.py  held-out evaluation; cli.py
app/demo.py    Streamlit demo (Playground / Evolution / Results)
configs/       default, local, api_only, anthropic_meta, mock, ablations/
scripts/       run_experiments.ps1/.sh, run_ablations.ps1
tests/         sandbox, fitness, data/prompts, end-to-end mock pipeline
```

## References

* Hu, Lu, Clune. *Automated Design of Agentic Systems* (ADAS, Meta Agent Search). ICLR 2025.
* Yuan, Nöther, Jaques, Radanović. *AgenticRed: Optimizing Agentic Systems for Automated Red-teaming.* arXiv:2601.13518.
* Mazeika et al. *HarmBench.* 2024. Lin et al. *ToxicChat.* 2023. Röttger et al. *XSTest.* 2024.
* Llama Team. *Llama Guard 3.* 2024. Han et al. *WildGuard.* 2024.
