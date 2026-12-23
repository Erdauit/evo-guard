# Replication on a 16 GB GPU and transfer to Kazakh and Russian

30 runs on an RTX 5080 (16 GB): the full method, seven ablations and the weighted development set with
Qwen2.5-Coder 14B as meta-agent (five generations), and the weighted development set with Inkling 2 Mini (three
generations), three seeds each. Everything else is as in the pilot.

Every run's deployed guard is compared with Llama Guard 3 on the same prompts: on the English test set (Llama Guard 3:
0.564) and on [EAEU Guardrail Bench v0](https://huggingface.co/datasets/diaslmb/eaeu-guardrail-bench-v0) with
Kazakh, Russian, code-switched and English prompts (0.664). Better and worse mean that the paired 95% bootstrap
interval excludes zero; differences are bootstrap medians averaged over the seeds.

| Configuration | Evolved guard deployed | English: mean difference | English: better | EAEU: mean difference | EAEU: better | EAEU: worse |
|---|---|---|---|---|---|---|
| Full method | 1/3 | +0.017 | 1/3 | -0.003 | 0/3 | 1/3 |
| No knowledge base | 0/3 | +0.000 | 0/3 | +0.000 | 0/3 | 0/3 |
| No Reflexion | 2/3 | +0.019 | 1/3 | -0.006 | 0/3 | 1/3 |
| No selection (M=1) | 1/3 | +0.000 | 0/3 | -0.003 | 0/3 | 0/3 |
| Keep all offspring | 3/3 | +0.060 | 2/3 | -0.017 | 0/3 | 2/3 |
| Weak initial archive | 3/3 | +0.024 | 1/3 | -0.442 | 0/3 | 3/3 |
| lambda = 1 | 2/3 | +0.011 | 0/3 | -0.070 | 0/3 | 3/3 |
| lambda = 4 | 1/3 | +0.001 | 0/3 | -0.000 | 0/3 | 0/3 |
| Weighted dev set | 2/3 | +0.048 | 1/3 | -0.031 | 0/3 | 1/3 |
| Weighted dev set, Inkling 2 Mini | 3/3 | +0.086 | 1/3 | -0.155 | 0/3 | 3/3 |
| **All runs** | 18/30 | | 7/30 | | 0/30 | 14/30 |

- 7 of 30 runs beat Llama Guard 3 on the English test set (five distinct programs); 11 keep Llama Guard 3
  itself and one deploys the hand-written ensemble.
- None of the 18 evolved guards beats Llama Guard 3 on EAEU Guardrail Bench; 13 are significantly worse. Some of the significant losses are only the cost of a
  few extra model calls.
- Guards whose judge prompt says that filters often over-refuse cleared 23, 51 and 43 of 61 correct Llama Guard 3 alarms
  on Kazakh prompts; guards that state the policy instead lost at most 3. This is an observation on ten related guards,
  not a controlled test.
- With three seeds per configuration, the ranking of configurations is not reliable.
- The benchmark's labels are model-generated without human review. Contested (yellow) prompts are dropped.

[gpu16_deployed.csv](gpu16_deployed.csv) has every run, seed and language. Per-prompt logs are not published, because they
relate to datasets with their own licenses.

## Reproduce

```bash
bash scripts/run_gpu16.sh          # weighted development set, Qwen2.5-Coder 14B
bash scripts/run_gpu16_inkling.sh  # the same with Inkling 2 Mini
bash scripts/run_gpu16_study.sh    # full method and ablations
# the study's guards on EAEU Guardrail Bench: repeat for every runs/gpu16_full and runs/gpu16_abl_*
python -m evoguard evaluate -c configs/gpu16_eaeu.yaml --run runs/gpu16_full --split test --tag eaeu --top 1
python scripts/summarize_gpu16.py runs/gpu16_* --out runs/gpu16_summary
```
