# Tinker runs: eval data and metrics

Outputs of `tk/train.py` (Inkling-2-Mini, Tinker free tier, LoRA rank 4) copied from the ignored `data_tinker/`.
Write-up: `docs/rlcr11_tinker.md`. Every RLCR-style run is labelled **exact** (expected RLCR reward over the 11
confidence values) or **sampled** (RLCR's reward at the one stated value).

## hotpot/ (HotpotQA, RLCR objective, Nov 25-27 2026)

- `pair/{exact,sampled}_s30{0,1,2}/log.jsonl`: the three paired seeds, 600 steps, dev evals every 50 steps.
- `lrprobe/exact_lr*/log.jsonl`: learning-rate probe (2.4e-4 chosen).
- `dev_dumps/`: per-question dev rollouts of the step-600 checkpoints (`{arm}_s30x.jsonl`, `base.jsonl`), summaries
  (`summary_*.json`) and the sampler weight paths used.

## rarefact/ (rare-facts QA, Dec 6-11 2026)

Each run dir has `log.jsonl` (start args, per-step train stats, eval events) and, for RLEC-family runs,
`eval_rows_NNNN.jsonl.gz` (per row: question id, target p, y, decision, stated confidence, tokens; 200 dev questions
x p in {0, 0.3, 0.6, 0.9}).

| run | objective | arm |
|---|---|---|
| rarefact_exact_think_s300 | RLCR | exact |
| rarefact_sampled_think_s300 / _nothink_s300 | RLCR | sampled |
| rarefact_rlec_think_s300 | RLEC (arXiv 2610.35059) | - |
| rarefact_rlecrlcr_think_s300 | RLEC + RLCR | sampled |
| rarefact_rlecrlcr_exact_think_s300 | RLEC + RLCR, drawn path (stopped at step 100) | exact |
| rarefact_rlecrlcr_exactw_think_s300 / _s301 | RLEC + RLCR, written path | exact |
| rarefact_rlecrlcr_exactw_g05_think_s300 / _g02_think_s300 | RLEC + RLCR, written path, + γ·y correctness bonus (`--gamma 0.5` / `0.2`) | exact |

Resumed runs re-log the steps after a restart; keep the last eval per step.

`eval_dumps/`: `varq_*` (greedy RLCR-prompt rollouts with q over the 11 candidates; base, step 200, step 600),
`ro200_base_*` (base rollouts used for the untrained threshold baseline), `force_rlec600.jsonl` (RLEC step 600
re-asked without the abstain instruction). Scripts: `tk/analysis/`.
