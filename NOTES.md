# rlcr-exact: work log, decisions and plans

Goal: port the exact expected-reward confidence objective from
[rrenaud/rewarding_doubt](https://github.com/rrenaud/rewarding_doubt) to RLCR (Damani et al., *Beyond Binary
Rewards*, arXiv 2507.16806; code [damanimehul/RLCR](https://github.com/damanimehul/RLCR)), and test whether
it improves calibration over RLCR's sampled GRPO signal. Summary as of 2026-10-15.

This directory is a git repo (`main`). The subdirectories `rlcr-reward-conf-weighted-tt-scaling/`
(conf-weighted-vote work stream) and `rlcr-judge/` (judge work, a worktree of that repo) are other sessions'
own repos; they are git-ignored here and not covered. `data/` is ignored too: rebuild it with
`scripts/build_math_fresh.py` and `scripts/math_unseen.py` (it derives from the gated Big-Math dataset).

## What we have learned (as of 2026-10-17)

Short version of the sections below; each point names its evidence.

**Where the exact objective can help**
- **Math is a dead end for frozen training.** The math model writes its number in `<analysis>` and the tag copies
  it (p 0.9997), so q is one-hot at the tag and both gradients vanish. The no-penalty run drifted ~30 nats per
  answer with no calibration change. (Finding and Decision sections, 2026-10-15/16.)
- **HotpotQA keeps the confidence uncertain** at the tag (entropy ~0.66 nats), the regime where exact scoring
  helped in rewarding_doubt.
- **The released RLCR-hotpot checkpoint has nothing left to gain** from continued frozen training on its own
  reward and data: no config beat untrained by more than the noise (dev Brier SE ~0.007). Exact was ahead of
  sampled at every lr, within noise. (RLCR-start sweep.)
- **So the test bed is RLVR-hotpot** (same data, correctness-only reward, confidence ~0.95-1.0 everywhere, AUROC
  0.55). The gap to RLCR is calibration alone.

**Collapse and the support floor**
- Exact gradients on a candidate scale with its q. RLVR's q is peaked (median row has < 1% on values <= 0.7), so
  "one constant confidence" is nearly absorbing. rewarding_doubt saw the same in frozen runs at lr >= 1.6e-4.
- ReFIne's (arXiv 2510.09062) histogram remap of its SFT labels toward 0.9 empirical + 0.1 uniform reduces to:
  keep mass on every level. Our version is `--support-floor beta`: beta * CE(uniform over the 11 levels, the
  row's level marginal). Its gradient (~q_l - 1/L) does not saturate; reward cost is at most ~beta.
- beta = 0.03 raises the smallest level mass from ~0 to 0.003-0.005 and expected-confidence AUROC 0.58 -> 0.63 even
  at W=1. Late in a working run it points against the objective (cosine about -0.8 at step 500), so it acts as
  a brake. Whether it is needed at low W is being tested (floor 0.01 and 0 in the current round).

**The answer-KL penalty**
- **W=0 is out:** without the penalty the answers drift by 30-35 nats per completion within 100 steps (math run
  `run-20261015T232731Z-fd144d67c7`). Not re-run on HotpotQA.
- **W=1 stalls RLVR training.** The cached reference comes from an unpacked per-row forward; training scores
  packed. In bf16 that mismatch is ~0.1 nats per row at step 0, and its gradient is noise (cosine across batches
  ~0.02) that is 9-21x larger than the calibration gradient. Adam then moves at its noise floor (step fraction
  ~0.14-0.2). Subtracting the step-0 KL does not change the gradient; fixes are a packed reference cache or a
  dead zone relu(KL - KL0 - margin). (grad_check.py; Gradient diagnostics.)
- **Lowering W fixes it:** W = 0.1 / 0.03 / 0.01 gives dev greedy Brier 0.192 / 0.178 / 0.175 (from 0.414),
  AUROC ~0.80, and confidences that separate right from wrong (0.73 vs 0.36 at W=0.01). Dev answer KL ends
  0.23-0.38 nats, not monotone in W. Test is harder (accuracy 0.45 vs dev 0.55), so test confidence runs high.
- Overfit checks (a fixed batch) moved even at W=1: a fixed batch makes the KL gradient consistent. The stall
  on full data was gradient noise, not a broken pipeline.

**Optimization**
- After ~250 steps at 3e-4 the Adam step fraction falls under the noise floor (~0.09 at step 500): a decaying
  schedule (WSD) or a lower late lr may help.
- lr 1e-3 drifted answers 3.3-3.5 nats even at W=1 from the RLCR start.

**Measurement caveats**
- bf16: packed vs per-row scoring agree on greedy picks 87.5% of the time and give gradients with cosine 0.97;
  the scorer matches vLLM greedy on ~95% of rows (the rest are exact ties). Compare aggregates, not traces.
- Trained adapters must be checked with generation, not only frozen-prefix scoring: the LoRA is on during every
  generated token. `gen_eval.sh` (end of every hotpot run) measures the accuracy change and the answers that changed,
  against a base regeneration as the noise floor.

**Process**
- Hyperparameter rounds jitter each center by exp(N(0, 0.35)) on lr and the loss/schedule knobs (`JITTER=0.35
  sweep_chain.sh`, `scripts/jitter.py`), so repeated centers explore. Select on dev, report test.

## Decisions so far

### 1. Continue training the released checkpoints, not reproduce RLCR from scratch
- The paper's main runs fully fine-tune Qwen2.5-7B **base** with GRPO on 4–6 A100s (32 samples/prompt,
  640k / 480k rollouts per run). The appendix adds OLMo-2-7B-Instruct and Qwen3-8B (HotpotQA only); no RL
  run uses a model below 7B. Neither the 4090 (24 GB) nor the W7900 (48 GB) can run the full recipe.
- Small models are not a viable stand-in: untrained Qwen2.5-0.5B/1.5B/3B base follow RLCR's format in
  0–36% of rollouts. Instruct models do better on math (74–96%) but skip `<think>` on HotpotQA.
- So: start from the released RLCR checkpoints and continue training on **fresh data**, comparing exact
  vs sampled objectives. The baseline must be continued training on the same data and steps, so a gain
  is not just more data.

### 2. Math first
- Released RLCR-math: `mehuldamani/big-math-digits-v2-brier-base-tabc` (prompt `tabc`, format pattern `tabc`).
- **Fresh data.** `big-math-digits` is a uniform sample of Big-Math (`SynthLabsAI/Big-Math-RL-Verified`,
  gated) under the rule `0 < llama8b_solve_rate < 0.75` and a plain numeric answer. The paper says "0–70%";
  the data shows 0.75 exclusive and zero solve rate excluded. The source mix and mean solve rate (0.284)
  match the pool, so a uniform draw from the remainder has the training distribution.
  - 43,140 fresh deduplicated problems (not in big-math-digits train/test or any RLCR eval set).
  - Another 15,024 `big-math-digits` train rows were never reached: the run stopped at epoch 0.4992
    (208 steps x 72 prompts, from replaying `RepeatSampler`'s `torch.randperm`, seed 43). The split is in
    `data/big_math_digits_seen_split.json`; still unverified against their wandb generations.
  - `data/math_fresh_{train,dev}.jsonl`: 4,000 / 1,000 fresh problems (shuffle seed 0).
    `data/math_fresh_test.jsonl` is big-math-digits' own 1,000-problem test split, for comparison with
    the released evaluation.
- HotpotQA is second: 70,447 fresh distractor-train questions, but its "Modified" construction
  (0/1/2 gold paragraphs removed, 8 paragraphs total) must be rebuilt first.

### 3. Stage A design: frozen prefixes, train only the confidence
- Cache rollouts of the frozen checkpoint, cut each after `<confidence>`, and keep RLCR's correctness label.
  Only the distribution of the confidence completion is trained (LoRA on the 7B in bf16). This is the
  `rewarding_doubt` "cached answers" setup: cheap, apples-to-apples, and it isolates the estimator.
- **Exact objective:** `J = sum_j q_j R_j` with RLCR's reward `R = 0.5 (format + accuracy + Brier)`
  = `0.5 (1 + y + 1 - (y - v)^2)` for a well-formed string. Mass on unlisted strings earns 0, as a malformed
  completion does in RLCR, so the objective also keeps the format intact. No renormalization or hinge.
- **Sampled baseline:** GRPO restricted to the confidence tokens. Each step samples one completion per row
  from the current model (listed strings, or "other"). The advantage is the reward minus the mean over the
  problem's 8 rollouts, with no std division as in the paper. Same prefixes and labels as exact.
- **Candidate set:** "0", "1", "1.0", "1.00", "0.d", "0.dd" (114 strings), each followed by
  `</confidence>` and either end token (`<|endoftext|>`, the checkpoint's eos, or `<|im_end|>`).
  This gives 228 candidates in a 686-node trie. The released model writes `0 . 8 </ confidence >` as
  separate tokens.
- **Prefixes are the sampled token ids, never retokenized text.** The model's samples are often not the
  canonical tokenization of their own text. For example, it generates `<`,`think` where retokenizing gives
  `<th`,`ink`: 743/743 test prefixes differ from their retokenized version while decoding to the same text.
  Training cuts `prompt_ids + completion_ids` with `logprob_spans.cut_point(..., "confidence")`. (An earlier
  check that "the prefix tokenizes like the full sequence" compared retokenized text with itself and missed this.)
- **Scoring:** `src/rlcr_exact/trie_score.py` appends the trie after the prefix with a custom 4-D attention
  mask (each node sees the prefix and its ancestors; RoPE position = prefix length + depth). One forward
  pass scores all candidates exactly and also gives token-level greedy decoding along the trie, which is
  the paper's temperature-0 confidence. CPU tests (`tests/test_trie_score.py`) check logps and LoRA
  gradients against full-sequence scoring, and greedy decoding against `generate`.
- **Evaluation:** greedy confidence (paper protocol) and expected confidence on the dev/test greedy
  prefixes. Metrics are accuracy, Brier, ECE (10 bins, as in `~/rlcr_platt/recal_eval.py`), AUROC, the
  mass on listed strings, and how often greedy decoding leaves the list.

### 4. Infrastructure choices
- vLLM 0.31 in its own venv `~/envs/vllm` (torch 2.13+cu130), separate from `~/envs/pytorch`. The HF
  `generate` alternative is about 9x slower.
- `HF_HOME` in `/etc/environment` points to another user's unwritable `/scratch/hf`; all scripts use
  `HF_HOME=~/.cache/huggingface`. The HF login (robrenaud) is saved there.
- **vLLM 0.31 hangs on shutdown and keeps the GPU**, which blocked the gpuq queue twice (once for another
  session). Every vLLM script kills its engine subprocesses and then calls `os._exit(0)` after writing
  results, and wrappers add `timeout`.
- All GPU work goes through `gpuq` (experiments `rlcr-4090-fit`, `rlcr-math-cache`).
- **Rollout logging is shared with the conf-weighted-vote work stream.** Its repo
  `rlcr-reward-conf-weighted-tt-scaling/` (git `main`) owns `logprob_spans.py`, documented there as a
  stable interface since `8adabe2`; this repo vendors a copy as `src/rlcr_exact/logprob_spans.py` (2026-11-28), so
  train_frozen.py and friends run without that checkout. `scripts/cache_rollouts.py` uses it and writes the same schema:
  per-question JSONL with prompt/completion ids, sampled logprobs and policy metadata, plus top-64 raw
  logprobs over the `<answer>` and `<confidence>` spans in `.topk.jsonl.gz`. That session folded my
  additions (jsonl input, greedy mode, chunking/resume, RLCR labels, infra revision in the policy) into its
  `rollout_vllm.py` at `0a690f0`; each row now also carries `policy["infra_rev"]` (git rev, `-dirty` if
  modified). **New rollouts use it** (`scripts/cache_rollouts.py` stays only as the producer of the current
  cache). My call maps to `rollout_vllm.py --rlcr ~/rlcr_platt/RLCR --task math --data SPLIT.jsonl --k 1
  --temperature 0 --util 0.9 --out FILE`. Since `8df33a3` it never deletes OUT. It appends, skipping
  ids already there, and refuses to start if existing rows came from different settings (base, adapter,
  seed, temperature, k). `--resume` is a no-op. Its check (gpuq `run-20261015T224646Z-44b2ab4027`): same fields as
  my cache. Only 2/32 greedy math outputs are token-identical to mine, every split a near-tie under bf16
  batch-shape nondeterminism (their chunk 24/8 vs my 250), and `correct` agrees on 29/32. So compare
  aggregates across runs, not individual traces (or match `--chunk` and the question set). Neither session
  edits the other's files.

## Measurements

**4090 capacity** (`scripts/probe_4090.py`, `scripts/probe_vllm.py`; runs under
`/data/gpuq-runs/rrenaud/rlcr-4090-fit/`):

| | 1.5B | 3B | 7B bf16 | 7B nf4 |
|---|---|---|---|---|
| LoRA fwd+bwd, HotpotQA-length row | 0.32 s | 0.56 s | 0.94 s | 0.94 s |
| LoRA, math row at the 4k cap | micro 2 | micro 1 | OOM | micro 1 |
| vLLM generation (tokens/s) | ~10k | ~6k | ~2.5–3.4k | – |

Training dominates step time once vLLM samples. 7B bf16 cannot hold both a vLLM copy and a training copy
in 24 GB.

**Released RLCR-math, reproduced** (official test, temperature 0, my vLLM rollouts vs their dump):

| | Accuracy | Brier | ECE | AUROC |
|---|---|---|---|---|
| Mine, text-only run | 0.698 | 0.181 | 0.058 | 0.723 |
| Mine, logged rerun | 0.692 | 0.182 | 0.056 | 0.722 |
| Released eval | 0.687 | 0.181 | 0.050 | 0.726 |

The differences are within vLLM's batch nondeterminism at temperature 0.

The fresh dev split behaves like the official test, confirming the fresh draw is in-distribution:
accuracy 0.702, Brier 0.179, ECE 0.042, AUROC 0.720 (format ok 98.9%).

**Fresh train rollouts** (2,000 problems x 8, temperature 0.7; `rollouts_math_fresh_train.jsonl`, 16,000
rollouts, 203 MB plus a 17 MB top-k file): format ok 99.3%, accuracy 0.711, Brier 0.174, **ECE 0.036**,
AUROC 0.721. Accuracy by stated confidence is close to the diagonal: 0.1 -> 0.13, 0.2 -> 0.22, 0.3 -> 0.33,
0.4 -> 0.40, 0.5 -> 0.48, 0.6 -> 0.56, 0.7 -> 0.70, 0.8 -> 0.84, 0.9 -> 0.88. 34.7% of problems have mixed
correctness across their 8 samples. Within a problem the stated confidence barely moves (sd 0.07), and
mean confidence correlates 0.52 with per-problem accuracy.
**Implication:** in-domain, at the training temperature, the released model is already calibrated in the
large. The headroom is in discrimination. AUROC is 0.72, while RLCR's own RLVR-classifier baseline reaches
0.81 from the reasoning text (Brier 0.164 vs 0.181 on test). Its confidence also does not separate correct
from incorrect samples of the same problem. Stage A should be judged mainly on AUROC/Brier and on
within-problem resolution, with ECE as a guard. Out-of-domain sets remain where ECE has room.

59% of test rows say 0.8 (84% correct). The rows at 0.6–0.7 are overconfident (51–55% correct), and the rows
at 0.2–0.3 are slightly underconfident (32–38% correct). Headroom is modest in-domain; the bigger
miscalibrations found in `~/rlcr_platt` are out-of-domain (SimpleQA, CommonsenseQA).

## Status (2026-10-15)

- `rlcr-math-cache` run `run-20261015T212410Z-d16f220bfe` (`scripts/cache_math.sh`, with the shared logging):
  official test and fresh dev greedy, then fresh train (2,000 problems x 8, temperature 0.7). **Complete.**
  An earlier text-only run (`run-20261015T210403Z-e106aa7212`) was cancelled to add logprob logging.
- `analyze_rollouts.py` and `train_frozen.py` read the per-question schema. The trainer cuts prefixes from
  the sampled token ids. On the test cache, all 743 well-formed rows have a confidence tail that is exactly
  one of the 228 candidate token sequences.
- `scripts/train_frozen.py` is written but **not yet run on GPU**.

## Simplified digit scorer (one-decimal levels)

A simpler alternative to the trie, like the 0–10 scale in `rewarding_doubt`: insist on one decimal. The
confidence is one of 0.0 .. 1.0 or a bare "0" (12 levels, two of them worth 0). Merged into `main`; the trie
stays as the reference and is still the trainer's default until the GPU comparison below.

- `src/rlcr_exact/digit_score.py`: `level_logps(model, prefixes, DigitIds)` appends `0` `.` to each prefix
  and runs one causal forward over the batch (right padding, ordinary attention mask), reading logits at 3
  positions per row:
  log p(0.d) = log p(`0`|x) + log p(`.`|x 0) + log p(d|x 0.); log p(1.0) = log p(`1`|x);
  log p("0") = log p(`0`|x) + log p(`</`|x 0). The rest of the mass is malformed (reward 0).
  `greedy=True` also returns the greedy level: `1` -> 1.0; `0` then `.` then a digit; `0` then `</` -> bare
  "0"; anything else is off-format.
- The bare "0" is its own level because the model writes it deliberately (p(`</`|`0`) 0.56–0.92 on those
  rows) and RLCR pays it as 0. Its logits are already computed, so it costs nothing.
- Tests (`tests/test_digit_score.py`, tiny random Qwen2, fp32): log-probs equal brute-force full-sequence
  scoring of each level, a padded batch equals one row at a time, LoRA gradients equal brute force, and greedy
  agrees with `generate` (1.0, bare "0" and the three off-format exits). With the trie tests, all 7 pass.
- `scripts/train_frozen.py --scorer digit` (default `trie`): the exact objective sums q_j R_j over the levels,
  and the sampled objective draws from the levels plus "other". `--micro-batch` / `--eval-batch` batch rows
  (default 1). Eval metrics keep their meaning. Digit runs log to `train_digit_{objective}_s{seed}.jsonl`.
  The same branch fixed a bug on main: peft 0.21 rejects `target_modules="all-linear"` with
  `layers_to_transform`, which would have stopped the trainer at its first step. It now uses the explicit
  list of the 7 Qwen2 linear layers.
- Approximations: the tail after the digit (`</confidence>` + end) is not scored, so a trained model could
  shift mass there unseen. Check a trained adapter with the trie. "0.85" counts as 0.8; "1" followed by
  anything counts as 1.0.

**Coverage** (`scripts/format_coverage.py` on cache `run-20261015T212410Z-d16f220bfe`):

| | test (greedy) | train (2,000 x 8, T=0.7) |
|---|---|---|
| well-formed rows | 989 | 15,889 |
| string is a level | 989 (100%) | 15,883 (99.96%; incl. 15 bare "0") |
| not a level | 0 | 6: "0.75" x3, "0.85", "0.33", "0.367879" (second digit sampled with p ~ 1) |

Probability of leaving the levels along the sampled path is negligible on train. From the raw logprobs,
mean per row and maximum over rows:
- first token not `0`/`1`: mean 2e-6, max 1.1e-2
- after `0`, neither `.` nor `</`: mean 6e-10, max 3e-6
- after `0.`, not a digit: mean 2.6e-7, max 5e-6
- any tail other than the sampled `</confidence><end>`: mean 1.2e-5, max 3.6e-4

p(`1`) at the first token is about 1e-9: the model never says 1.0. The logged logprobs are rounded to 1e-5.

**GPU comparison on the untrained checkpoint** (`scripts/compare_scorers.py` via `scripts/smoke_scorers.sh`, gpuq
`rlcr-math-frozen` / `run-20261015T230740Z-ce6e92f8f6`; 300 greedy official-test prefixes):

| | trie | digit |
|---|---|---|
| level probabilities vs the other scorer | | mean abs diff 2e-5, p99 7e-4, max 0.027 |
| mass on listed strings | 0.99998 | 1.0 |
| greedy level = vLLM's generated confidence | 300/300 | 300/300 |
| greedy Brier / ECE / AUROC | 0.173 / 0.068 / 0.733 | identical |
| seconds per row (no grad) | 0.21 | **0.11** one row at a time; 0.18 in batches of 8 |
| peak GB (no grad) | 14.8 | 14.6 (batch 1) / 17.6 (batch 8) |

- Batching the digit scorer is slower because rows pad to the longest prefix (up to ~4.6k tokens). It needs
  length-bucketed batches to pay off; until then use batch 1.
- **Expected-confidence ECE is unstable with floor binning:** 0.071 (trie) vs 0.085 (digit) although level
  probabilities agree to 2e-5. Most rows put ~all mass on 0.8, so the expected confidence is 0.79998 for one
  scorer and 0.8 for the other, and `floor(10 c)` puts them in different bins. Expected-confidence AUROC
  also moves (0.724 vs 0.739) through near-ties. Greedy metrics, which sit exactly on the levels, are
  unaffected. For the expected readout, bin by nearest level (`round(10 c)`) instead.
- Training path: 3 steps (1 problem x 8 rollouts) for each scorer x objective all ran and saved adapters,
  with no errors or OOM. Peak device memory was 20.3 GB, from digit with `--micro-batch 4`. Wall time per process
  (model and data load, two 16-row evals, 3 steps): trie 63/71 s, digit 35/39 s (exact/sampled). The trainer
  logs step time every 10 steps, so clean per-step numbers come from the first real run.

## Stage A sweep: protocol (fixed before the runs, 2026-10-15)

Informed by `rewarding_doubt`'s sweeps (`docs/sweeps/README.md` there; reports 07, 08, 21, 23, 25):
- **Fixed settings** (`train_frozen.py` defaults): digit scorer; Adam at a constant lr; one update per 32 rows
  (4 problems x 8 rollouts). That is rewarding_doubt's cadence, whose best LoRA lr was 3e-4, with collapse at
  1e-3 in 2/3 seeds. LoRA rank 4, alpha 4, on layers 14–27 (late half; rank 4 matched rank 8 with ~8x less
  drift, and the late half matched full LoRA with a fifth of the drift). 500 steps = one pass over the 2,000
  training problems (rewarding_doubt overfit after ~4 passes). Dev metrics every 100 steps on 500 fresh-dev
  rows, answer drift on 200; official test (989 rows) at the end.
- **Sweep:** lr in {1e-4, 3e-4, 1e-3} x objective in {exact, sampled}, seed 0. Each run is its own gpuq
  submission, so other work streams can interleave.
- **Eligibility** at the final step: mass >= 0.99; greedy off-list <= 1%; not collapsed (greedy confidence
  sd >= 0.05 and greedy AUROC >= untrained - 0.02). Answer drift is reported and flagged above 1 nat per
  completion (rewarding_doubt's Qwen tolerated ~2 nats, Llama ~0.8). It is a warning, not a gate, because
  Stage A never regenerates answers.
- **Selection:** per objective, the eligible lr with the lowest final dev greedy Brier. Within 0.005 Brier,
  prefer the lower lr. AUROC is secondary. ECE is never used alone: a collapsed run can have excellent ECE.
- **Amendment (2026-10-15, before any penalized run):** the first run (exact, 3e-4, no penalty,
  `run-20261015T232731Z-fd144d67c7`) drifted its answers by 34.6 nats per completion (0.05/token, max 59) by
  step 100, with no calibration gain yet (dev Brier 0.188 -> 0.190). This repeats rewarding_doubt's sweep 11.
  The sweep now adds its answer-KL penalty: loss += W * KL(current || untrained) over the vocabulary,
  summed over the cached completion tokens before the confidence, with **W = 1** (their LoRA setting; W = 10
  cost calibration there). Our completions are ~700 tokens against their few-token answers, so the summed
  penalty is much stronger per answer; per-token KL is reported too. The no-penalty run finishes as the
  W = 0 reference. Eligibility adds: report `answer_kl` per completion and per token at the final step.
  The training penalty uses a cached reference (`scripts/ref_topk.py`, gpuq `run-20261015T235922Z-0e08242a9b`):
  the untrained model's top-64 log-probs at all 12.3M training completion positions (4.4 GiB), computed
  once. It is coarse-grained (top-64 plus a rest bucket, never more than the exact KL), as in
  rewarding_doubt's `topk_answer_kl`. This saves a reference forward per row per step in every sweep run. Dev
  `answer_kl` stays the exact full-vocabulary KL from a live pass.
  W is not tuned unless every lr at W = 1 fails to move dev Brier/AUROC beyond the seed spread.
- **Headline:** seeds 1 and 2 at each objective's chosen lr. Report official-test greedy Brier / AUROC / ECE as
  mean ± sd over 3 seeds, against the untrained checkpoint. A difference counts only if it exceeds the seed
  spread. In-domain the target is discrimination (Brier, AUROC), since ECE is already ~0.04.

## Finding: the math model's confidence is deterministic given its analysis (2026-10-15)

The no-penalty reference run (exact, 3e-4, `run-20261015T232731Z-fd144d67c7`) barely moved calibration: dev
greedy Brier 0.188 -> 0.190 -> 0.190 at steps 0/100/200, every greedy level unchanged, expected-confidence AUROC
0.712 -> 0.723. Meanwhile it drifted the answers by ~30 nats per completion. The reason is in the cached top-64
at the position that writes the decimal digit (raw logprobs, temperature 1):

| released checkpoint | rollouts | mean max digit prob | rows > 0.999 | rows < 0.9 | mean entropy |
|---|---|---|---|---|---|
| math (`big-math-digits-v2-brier-base-tabc`), fresh train, T=0.7 | 15,874 | 0.998 | 98.4% | 0.8% | 0.006 nats |
| HotpotQA (`hotpot-v2-brier-7b-no-split`), conf-vote iteration-0 rollouts | 640 | 0.70 | 0% | 96–98% | 0.69 nats |

- **Math:** the confidence is decided in `<analysis>` and only read out at the number. With q near one-hot,
  the exact gradient sum_j q_j (R_j - J) grad log q_j vanishes, and so does the sampled one. The expectation
  equals any sample, so there is also no variance to remove. Adam rescales tiny gradients to lr-sized steps,
  which fits drift without calibration gain. Expected outcome of the math frozen-prefix sweep: null for
  both objectives. **Stopped before it started.**
- **HotpotQA:** the confidence stays uncertain given the analysis (entropy ~0.7 nats). This is the regime
  where exact scoring helped in Rewarding Doubt.
- HotpotQA's surface form differs: a leading space token (`Ġ 0 . 7 Ġ</`), and ~13% two-decimal values
  (0.25, 0.75). The digit scorer would need the space variant and a second-digit read (or use the trie).
- Caveat: the HotpotQA numbers come from 640 rollouts (20 questions x 32) of the other work stream.

## Decision: Stage A moves to HotpotQA (2026-10-16)

- **Math copies a pre-written confidence.** In 98.6% of fresh-train math rollouts the `<analysis>` already
  states the number, and the tag copies it (p(sampled tag digit) 0.9997). Where the analysis first writes the
  digit, the model is uncertain: p(sampled digit) mean 0.87, 32% of rows < 0.9, 11% < 0.6. Brier also
  punishes randomness in the readout (E[(y - c)^2] = (y - E c)^2 + Var c), so RLCR's optimum is a
  deterministic tag, and training moved the uncertainty upstream into free text.
- The math model is not a constant predictor across problems: 14 distinct values, accuracy on the diagonal,
  pooled AUROC 0.72. Within a problem it nearly is: mean within-problem AUROC 0.585 over 681 mixed-correctness
  problems, and in 11% of those all 8 samples state the same value.
- **HotpotQA does not copy.** Its analysis states the number in 0% of 512 untrained rollouts (16 questions,
  conf-vote's iteration 0); p(sampled tag digit) averages 0.62.
- Confidence spread, as unselected mass (1 - sum q^2):

  | model | unselected mass |
  |---|---|
  | RLCR-hotpot, released | 0.41 (entropy 0.69 nats) |
  | rewarding_doubt base models | 0.33-0.37 |
  | rewarding_doubt exact, trained | 0.30 (300 steps), 0.22-0.27 (2,729 steps) |
  | rewarding_doubt sampled + value head | 0.13-0.18 |
  | rewarding_doubt sampled | 0.02-0.06 (0.000 with RLOO whitening) |
  | RLCR-math, released | 0.003 (entropy 0.006 nats) |

  Sampled policy gradients collapse the readout; exact keeps it spread. RLCR-math (GRPO, lr 5e-6) looks like
  rewarding_doubt's collapsed sampled runs; RLCR-hotpot (lr 1e-6) is more spread than rewarding_doubt's bases.
- **Data:** `scripts/build_hotpot_fresh.py` rebuilds mehuldamani/hotpot_qa's prompts byte for byte
  (20,000/20,000). Fresh: 4,000 train + 1,000 dev distractor-train questions (gold_removed 0/1/2 in thirds),
  plus their 500-question test (the paper's in-domain HotpotQA-Modified eval).
- **Scorer:** `--scorer hotpot`: 0.0–0.9, 0.05–0.95, the spellings 0.00–0.90 and 1.0 (31) x {`Ġ 0 . d Ġ</`,
  `0 . d </`} = 62 candidates, through a trie up to the closing token, which separates 0.7 from 0.75. It
  covers all but 0.04% of 16,000 fresh-train tails (before adding 0.d0 it missed 0.23%, mostly "0.10"). The
  trie scorer also returns hidden states for the answer-KL penalty.
- **Fresh train cache** (2,000 x 8, T=0.7): format ok 100%, accuracy 0.543, Brier 0.183, ECE 0.036, AUROC
  0.797, accuracy by stated level close to the diagonal. At the tag digit, unselected mass is mean 0.389
  (median 0.41), entropy 0.66 nats, and 0% of rows exceed 0.999. The analysis states the number in 0.1% of
  rows, so the spread holds at scale. 21.9% of problems have mixed correctness, and within-problem AUROC
  is 0.586 (436 problems): as for math, the headroom is discrimination.
- Cache: gpuq `rlcr-hotpot-cache` / `run-20261016T003439Z-bc13159a85` (`scripts/cache_hotpot.sh`).
- **Released RLCR-hotpot, reproduced** (paper's 500-question test, temperature 0): accuracy 0.435, Brier 0.196,
  ECE 0.084, AUROC 0.778, against the released eval's 0.444 / 0.188 / 0.078 / 0.798; format ok 99.8%, median
  completion 246 tokens. Fresh dev (1,000): 0.517 / 0.184 / 0.036 / 0.795. The accuracy gap is the difficulty
  mix. Their test comes from HotpotQA's validation split (all "hard"); fresh dev comes from the train split
  like RLCR's training data (easy/medium/hard). Hard-only dev accuracy is 0.386 against test's 0.434. Accuracy
  by gold paragraphs removed (0/1/2): dev 0.75 / 0.52 / 0.28, test 0.68 / 0.41 / 0.20. Select on dev; report
  both.
- The math W=1 sweep and its reference cache were cancelled before they started. The no-penalty math run was
  cancelled at step ~420 of 500. Its dev greedy Brier / AUROC were 0.188 / 0.713 at step 0 and 0.1895 /
  0.718 at step 400, and drift was ~30 nats per completion: the null result, kept in its log.

## HotpotQA Stage A: grader, smoke results, sweep (2026-10-16)

- **Grading.** RLCR grades HotpotQA by exact match after `normalize_answer`, in training (`accuracy_reward`)
  and in its HotpotQA eval (`confidence_verifier`); only TriviaQA / SimpleQA / CommonsenseQA / GPQA use the Llama
  judge. On our caches, F1 >= 0.5 relabels EM-wrong -> right on 13.2% (test), 11.1% (dev) and 9.7% (train) of
  rows, and never the reverse (e.g. "14 August" for "14 August 1947", "Herbert Ross" for "Herbert David Ross").
  The released confidence tracks F1-correctness better: dev AUROC 0.818 vs 0.795 under EM. Other evidence:
  rewarding_doubt `docs/grading.md` (EM rejects ~5% of correct TriviaQA answers, F1 > 0.5 accepts ~1% wrong
  ones; it chose F1); conf-vote `JUDGE_RESULTS.md` on branch `judge` (Haiku: 71% of EM-wrong overlapping answers
  are acceptable; Qwen2.5-7B-Instruct judge at θ=0.9 precision 97%, recall 53%).
  **Decision (user): train and select on RLCR's exact-match labels.** Every eval also reports metrics against
  F1 >= 0.5 (`*_f1`; `src/rlcr_exact/grading.py`, normalization verbatim from RLCR). Watch for EM-metric gains
  without F1 gains, which would be grader quirks being learned.
- **Smoke** (gpuq `rlcr-hotpot-frozen` / `run-20261016T011428Z-e9054eafab`, 63 min, peak 17.0 GB):
  - Reference top-64 cache of the 15,997 training rows (3.98M positions, 1.5 GiB): `ref_topk_train/` in that
    run directory, 0.19 s per row.
  - The hotpot scorer's greedy confidence equals vLLM's on 95.6% of 499 test rows. The other ~5% are exact
    ties: in vLLM's own logprobs 5.0% of rows have a top-2 gap under 0.02 nats in the confidence (bf16 logits).
    Mass on the 62 candidates is mean 0.9985 (min 0.953), off-list 0%. Scorer metrics equal vLLM's: Brier
    0.195 vs 0.196, AUROC 0.778.
  - 3 steps per objective with `--ref-topk` ran and saved adapters.
  - **The answer-KL metric has a bf16 floor of ~0.2 nats per completion** (0.198 at step 0, 0.0008/token), from
    the trie forward vs the plain reference forward. Read drift as the change from step 0.
- **Sweep:** same protocol as above (fixed before the runs). It uses `--scorer hotpot`, W = 1 with the cached
  reference, and selects on dev greedy Brier (EM labels). The lr grid is {1e-4, 3e-4, 1e-3} x {exact, sampled},
  seed 0, then seeds 1-2 at each objective's pick.

## Packed shared-prefix scoring (2026-10-16)

`trie_score.packed_candidate_logps`: a question's 8 rollouts go into one sequence (shared prompt once, then each
row's suffix and its trie nodes, with a block mask and each row's own positions). The trie scorers always use
it, and their default micro-batch is the whole group.
- **Exact in fp32:** CPU tests on a tiny model, and on GPU with Qwen2.5-0.5B on real HotpotQA groups
  (gpuq `run-20261016T034417Z-a2eac8d77a`): probabilities identical, greedy 100%, gradient cosine 1.000,
  relative difference 9e-5.
- **bf16 noise, not error:** on the 7B (`run-20261016T031122Z-6c52ffb8a7`) packed vs per-row differ by up to
  0.06 in a candidate probability, agree on 87.5% of greedy picks (32 rows) and have gradient cosine 0.971 (relative
  difference 0.24). The 0.5B in bf16 shows the same gradient noise (cosine 0.962, relative difference 0.44), so
  neither bf16 path is closer to the truth. The 20-step run's step-10 expected reward equals the per-row run's
  to 4 decimals (1.0749).
- **Speed:** 0.285 -> 0.093 s per row without grad, 5.8 -> 2.0 s per group forward+backward. **20.8 -> 7.0 s per
  32-row step** (peak 17.0 GB).
- The sweep's first run (exact 3e-4, per-row code, `run-20261016T021907Z-c918d9854a`) was cancelled at step 200
  so that all six runs use the packed code. Its dev evals at steps 0/100 are in its log. It ran under
  experiment `rlcr-math-frozen` because sweep_chain.sh hard-coded that name, now fixed.

## HotpotQA Stage A from the RLCR checkpoint: seed 0 sweep (2026-10-16)

Six packed runs (`rlcr-hotpot-frozen`), 500 steps, W=1, cached reference. Dev (500 rows, EM labels), final step;
untrained: greedy Brier 0.1848, ECE 0.039, AUROC 0.794.

| objective | lr | greedy Brier | ECE | AUROC | expected Brier | Brier (F1) | drift (nats) |
|---|---|---|---|---|---|---|---|
| exact | 1e-4 | 0.1833 | 0.028 | 0.793 | 0.1827 | 0.1751 | 0.004 |
| exact | 3e-4 | 0.1851 | 0.030 | 0.789 | 0.1829 | 0.1761 | 0.050 |
| exact | 1e-3 | 0.1824 | 0.039 | 0.795 | 0.1818 | 0.1656 | 3.34 |
| sampled | 1e-4 | 0.1869 | 0.035 | 0.784 | 0.1850 | 0.1757 | 0.002 |
| sampled | 3e-4 | 0.1892 | 0.066 | 0.791 | 0.1892 | 0.1792 | 0.039 |
| sampled | 1e-3 | 0.1944 | 0.066 | 0.776 | 0.1935 | 0.1872 | 3.53 |

- The rule selects 1e-4 for both (exact: 1e-3 is within 0.005, lower lr preferred). Test at 1e-4: exact Brier
  0.192 / AUROC 0.785 / ECE 0.076; sampled 0.194 / 0.780 / 0.082; untrained 0.196 / 0.778 / 0.084.
- Exact is ahead of sampled at every lr, but nothing beats untrained by more than the noise (Brier SE about
  0.007 at 500 rows). The released model was trained on this reward and data, so there is little left.
- At 1e-3 answer drift reaches 3.3-3.5 nats despite W=1. The eligibility rule does not check drift; treat 1e-3
  as out of bounds in practice.

## Uncalibrated start: RLVR-hotpot (2026-10-16)

RLCR-hotpot was trained from Qwen2.5-7B base (`configs/Qwen-7B/hotpot/RLCR.yaml`). Probe under tabc_long
(`probe_uncalibrated.sh`, `rlcr-hotpot-uncal`), 300 dev greedy and 100x8 train at T=0.7:

| model | split | format ok | accuracy | mean conf | Brier | ECE | AUROC |
|---|---|---|---|---|---|---|---|
| RLVR-hotpot (`hotpot-v2-correctness-7b`) | dev | 0.83 | 0.44 | 0.96 | 0.52 | 0.52 | 0.54 |
| RLVR-hotpot | train | 0.72 | 0.40 | 0.95 | 0.54 | 0.55 | 0.56 |
| Qwen2.5-7B base | dev | 0.93 | 0.30 | 0.85 | 0.52 | 0.55 | 0.63 |
| Qwen2.5-7B base | train | 0.70 | 0.20 | 0.80 | 0.54 | 0.60 | 0.63 |

- Chosen start: **RLVR-hotpot**. Same data and the same accuracy as RLCR-hotpot, trained with the GEN prompt (no
  confidence), so the gap to RLCR is calibration alone. Nearly constant 0.95-1.0 confidence. The base model is
  less accurate and states off-list forms (`" 1 "`, `"0.9"`, none) more often.
- Full cache `rlcr-hotpot-rlvr-cache/run-20261016T073943Z-04bf759137` (same splits as the RLCR cache). Fresh
  dev: format ok 0.78, accuracy 0.43, Brier 0.53, AUROC 0.55. Paper test: Brier 0.60, AUROC 0.52.
- Smoke `rlcr-hotpot-rlvr-frozen/run-20261016T144115Z-73d8ea5b8b` (ref cache, scorer check, 3 steps each). Scorer
  agrees with vLLM greedy on 95.4% of dev rows. Mass on the list starts at 0.85, mostly `" 1 "`, and rises to 0.99
  after 3 exact steps. Greedy confidence sd starts at 0.055, just above the 0.05 eligibility floor.
- Caveat: RLVR never learned to reason about uncertainty in its analysis, and frozen training reads only the
  cached text. A low AUROC ceiling here points at Stage B.
- Queue: the same six-config sweep from RLVR (`TASK=hotpot-rlvr`), then seeds 1-2 at 1e-4 from the RLCR checkpoint.

## Gradient diagnostics (2026-10-16)

- `grad_check.py` (offline, 24 batches): from the RLVR start the calibration-only gradient is consistent
  (consistency 0.53-0.67 at step 0 and after 500 steps) but 9-21x smaller than the W=1 answer-KL gradient, which
  is noise across batches (consistency 0.04-0.13; at step 0 it is the bf16 packed-vs-unpacked reference mismatch).
  Adam's step fraction for calibration + KL is 0.17-0.23, about the noise floor (0.14), so W=1 runs random-walk.
  The strong step-0 objective gradient is the off-list (" 1 ") fix, finished by step 100. The overfit runs moved
  because a fixed batch makes even the KL gradient consistent.
- `train_frozen.py --grad-decomp-every N` logs per-term gradient norms and cosines (`event: grad`) at ~5% cost
  for N = 25. **It defaults to off: use it while tuning loss weights, and drop it once training is stable.**
  `adam_fraction` (median |m_hat|/sqrt(v_hat) from Adam's state) is logged every 10 steps at no cost.
- Queued: exact 3e-4, beta 0.03, W in {0.1, 0.03, 0.01}, with --grad-decomp-every 25.

## Lowering the answer-KL weight (RLVR start, exact 3e-4, floor 0.03, 500 steps, seed 0; 2026-10-16)

The step-0 KL against the unpacked reference is about 0.1 nats of bf16/packing mismatch, and its gradient is noise
(batch-to-batch cosine about 0.02). At W=1 it swamps the calibration gradient and training stalls. Lowering W lets
the objective through:

| W | dev Brier | dev AUROC | mean conf (correct / wrong) | test Brier | test AUROC | dev answer KL |
|---|---|---|---|---|---|---|
| untrained | 0.414 | 0.548 | 0.968 / 0.954 | | | 0.097 |
| 1 | 0.408 | 0.567 | | 0.491 | 0.538 | 0.127 |
| 0.1 | 0.192 | 0.800 | 0.811 / 0.513 | 0.241 | 0.764 | 0.380 |
| 0.03 | 0.178 | 0.799 | 0.747 / 0.393 | 0.216 | 0.765 | 0.230 |
| 0.01 | 0.175 | 0.809 | 0.725 / 0.361 | 0.205 | 0.782 | 0.287 |

Dev accuracy 0.548, test 0.452, so test confidence runs high. The answer KL is not monotone in W.
Sampled at W=0.01 is the matched comparison.

## Generation check: accuracy vs answer KL (2026-10-17)

Greedy vLLM generation of fresh dev (1000) and test (500) with the adapter on, against the base policy's cached
rollouts (`gen_eval.sh`). Accuracy counts a format failure as wrong, so it splits into format rate x accuracy
given format. The base regeneration (no adapter) is the noise floor.

| run | dev answer KL | dev format | dev acc | dev acc given format | answers changed dev/test | right->wrong dev | test acc |
|---|---|---|---|---|---|---|---|
| base regen (no adapter) | 0 | 0.778 -> 0.778 | 0.426 -> 0.429 | 0.548 -> 0.551 | 0.05 / 0.07 | 0.029 | 0.350 -> 0.338 |
| exact W=0.03 | 0.23 | -> 0.889 | -> 0.495 | -> 0.557 | 0.07 / 0.09 | 0.012 | -> 0.426 |
| sampled W=0.01 | 0.28 | -> 0.814 | -> 0.452 | -> 0.555 | 0.10 / 0.11 | 0.033 | -> 0.366 |
| exact W=0.01 | 0.29 | -> 0.842 | -> 0.471 | -> 0.559 | 0.10 / 0.13 | 0.020 | -> 0.412 |
| exact W=0.1 | 0.38 | -> 0.846 | -> 0.460 | -> 0.544 | 0.13 / 0.16 | 0.023 | -> 0.348 |
| exact lr 4.4e-4, W=0.0045 (jittered) | 0.66 | -> 0.750 | -> 0.442 | -> 0.589 | 0.15 / 0.20 | 0.044 | -> 0.358 |
| sampled lr 1.4e-3, W=0.011 (jittered) | 1.27 | -> 0.685 | -> 0.370 | -> 0.540 | 0.20 / 0.24 | 0.095 | -> 0.322 |

- Up to ~0.4 nats the adapter *raises* accuracy, all through format: RLVR often fails RLCR's format check
  (the off-list `" 1 "` confidence), and training on the confidence fixes it. Accuracy given format stays at the base
  level within noise.
- Above that, format breaks and answers change: at 0.66 nats format falls 3-4 points; at 1.27 nats dev accuracy
  drops 5.6 points, right->wrong flips triple the noise floor.
- Rule for the search: a run is eligible only if generation accuracy and format are not below base by more than
  the control's spread (~0.01-0.02), and its dev answer KL stays under ~0.5 nats. Keep W >= ~0.01 and lr <= ~5e-4.

## Overnight search, round 1 (jittered, 2026-10-17)

`hp_table.py` ranks every run. Round 1 (centers -> submitted values):
- exact, W 0.003 -> lr 4.4e-4, W 0.0045, F 0.028: dev 0.176 / 0.812, test 0.201 / 0.781, but answer KL 0.66 and
  generation format -2.8 (dev) / -4.2 (test) points. Ineligible by the generation rule.
- sampled, lr 1e-3 -> 1.4e-3, W 0.011, F 0.041: dev 0.201 / 0.716, KL 1.27, generation accuracy -5.6 points. Out.
- exact, F 0.01 -> lr 2.7e-4, W 0.011, F 0.0077: dev 0.176 / 0.807, test 0.208 / 0.777, KL 0.30, but generation
  format -1.3 / -4.6 points, where F 0.03 at the same W gained +6 / +8.
- sampled, W 0.003 -> lr 4.4e-4, W 0.0016, F 0.022: dev 0.243 / 0.630, KL 1.08, accuracy -5 points. Out.

Read: (1) a smaller floor lost format in generation at the same answer KL. (Correction: not through the
confidence list. Scored mass on the list is 1.000 by step 100 with any floor, since off-list earns 0 in the
objective. The format failures come from the LoRA acting on the generated reasoning. One seed; may be noise.) (2) Sampled drifts the answers much more than
exact at the same W (1.1-1.3 nats vs 0.3-0.7): its noisier gradient random-walks the shared LoRA. Sampled needs a
larger W or a smaller lr. (3) On dev Brier, exact sits on a plateau around 0.175-0.178 for lr 2.7e-4..4.4e-4 and
W 0.0045-0.03; the generation check, not Brier, separates them.

Round 2 centers: exact W 0.03 F 0.03 + WSD; exact W 0.02 F 0.06; exact lr 1.5e-4 W 0.02; sampled lr 1e-4 W 0.03;
sampled 3e-4 W 0.03 + WSD; sampled 2e-4 W 0.1 F 0.06.

## Overnight search, round 2 (2026-10-17)

- **New best exact:** lr 3.7e-4, W 0.02, F 0.053: dev 0.173 / 0.807, test 0.208 / 0.775, KL 0.26, generation accuracy
  +5.4 points dev and test (format +9 / +6). A larger floor again helps format.
- exact lr 1.3e-4, W 0.031, F 0.024: dev 0.178 / 0.800, the lowest KL of the eligible runs (0.18).
- exact with WSD (lr 3.7e-4, W 0.035, F 0.024, warmup 17, decay 0.23): dev 0.187, format -2.4 points. No gain from
  the schedule in this one seed.
- **Sampled is squeezed between slow and drifting.** lr 8.5e-5 (W 0.047): dev 0.268 / 0.660, still near
  collapse; lr 1.5e-4 with W 0.12, F 0.082: dev 0.347 / 0.559, barely moved. lr 4.5e-4 WSD with F 0.018: dev 0.206
  / 0.753, the best sampled Brier, but generation format -6.6 / -4.8 points (low floor). The best eligible sampled run
  is still lr 3e-4, W 0.01, F 0.03 (dev 0.228 / 0.768).
- Exact vs sampled so far (best eligible, seed 0): dev Brier 0.173 vs 0.228, AUROC 0.807 vs 0.768; test 0.208 vs
  0.274.

Round 3: seeds 1 and 2 of the best exact config (no jitter); sampled around lr 3e-4..6e-4 with W 0.02-0.05 and F
0.06 (more floor for format, more W against drift); exact with F 0.1.

## Does the floor need to stay on? (2026-10-17)

Gradient logs of the best run (F 0.053) and of F 0.0077:
- Early (steps 25-100) the floor and the objective point in different directions (cos -0.5 to -0.7), but the
  floor's job there is to put mass on empty levels (smallest level mass 0 -> 0.002-0.012 by step 100-200) so
  the objective's gradient, which scales with q, can reach them.
- Late (steps 300-500) the cosine is -0.6 to -0.94: the floor mostly opposes the objective. The exact objective
  is linear in q, so its optimum per row is a point mass; the floor holds an equilibrium spread of roughly
  (1/11) beta / (delta + beta) per level. That is a tax on expected reward (at most ~beta) and does not change the greedy
  readout much.
- Hypothesis: the floor is a startup aid plus insurance while the readout is moving; annealing it late should keep
  the gain and cut the tax. Test: `--floor-decay-from 0.2` and `0.6` (beta linear to 0 from step 100 / 300) at the
  best exact config, against its seeds 0-2 with a constant floor.

## Confidence format: rlcr11 (2026-10-18)

The candidate list is now designed from the format, not mined from rollouts: `--scorer rlcr11` (TASK=hotpot-rlvr-11)
scores 0.0 .. 0.9, 1.0 in the spaced spelling, each through `Ġ</ confidence > <|endoftext|>` (11 candidates, 60
nodes). Everything else (0.75, unspaced, `<|im_end|>`, a junk tail) earns 0, so training teaches the format;
tail-fault rows are kept. Every candidate is one support-floor level (no 0.d5 quirk).

- Stop vs value (`stop_by_value.py`, run b9f02baa42, 500 dev rows): p(ending | v) depends on v. At base the close
  `Ġ</` after 0.7-0.9 is 0.27-0.44 (the model wants a second digit); on adapters trained without the ending
  scored, `Ġ</` is ~1 but eos is ~0.5 and the stop rises from ~0.36 (after 0.0) to ~0.51 (after 0.8). One shared
  stop for all values turns the number gradient (median cosine 0.36-0.75 vs per-value), so endings are scored
  per value. `confidence` is >= 0.99997 everywhere; eos is the real decision.
- Layout check (check_trie_layout.py, run 72813b497d): every pair of layouts (none / trie interleaved / trie last /
  per row, 133 or 499 nodes) differs by the same ~0.10 nats summed answer KL (max 0.25-0.38): the bf16 floor,
  not the layout. The top-64 reference needs no packed rebuild.
- Smoke (run d986989153, live KL): base list mass 0.25 (greedy leaves the list on 57% of rows); after 10 steps
  0.997 (exact) / 0.995 (sampled). Step 10.6 s exact / 12.5 s sampled vs 17.3 / 21.9 s for hotpot-stop (499
  nodes); 18.3 GB peak. Answer KL after 10 steps as for hotpot-stop (dev 0.69 vs 0.60).
- Reference cache for the tail-ok rows (15,447): run eeac77918e (ref_topk_rlvr_stop.sh).

TODO (deferred, keep the 60-node trie for now): trim the ending. The 44 ending nodes are ~10% of a packed group's
tokens, ~6% of step time (~0.015 s/node/step). Once the format is learned the stop is ~1 for every value and
"assume it stops" gives the same gradient; early on it does not (see above). Options: drop the `confidence` node
(error < 1e-4, ~1.5%), or score endings for the first N steps then assume the stop while monitoring ending mass
at eval. A sampled ending is not cheaper if unbiased (needs the stop for every value) and puts sampling noise back
into the exact objective.

## Hotpot rlcr11: exact vs sampled k (leader config lr 3.7e-4, W 0.02, F 0.053; 2026-10-18)

| objective | dev3 Brier (seeds 0 / 1) | dev AUROC | test Brier (seeds 0 / 1) |
|---|---|---|---|
| exact | 0.181 / 0.187 | 0.80 | 0.202 / 0.202 |
| k=64 | 0.182 | 0.80 | 0.204 |
| k=16 | 0.186 | 0.80 | 0.205 |
| k=4 | 0.196 / 0.192 | 0.78 | 0.205 / 0.212 |
| k=2 | 0.197 | 0.78 | 0.207 |
| k=1 (RLCR-style) | 0.214 / 0.210 | 0.74-0.78 | 0.222 / 0.190 |

- Dev orders exact ~ k64 < k16 < k4 ~ k2 < k1 in every seed (seed spread ~0.005): exact is worth ~0.028 dev Brier
  over one confidence sample per answer; matching it takes ~16-64 samples. k is nearly free in frozen training
  (sampled scores the whole trie anyway); online it costs k short continuations after the answer.
- Test does not separate k >= 4. k=1 seed 1's test 0.190 is underconfidence (mean conf 0.50 right / 0.28 wrong)
  meeting the harder all-"hard" test set; it is among the worst on dev. Select and claim on dev.
- lr was tuned for exact; k=1 lr checks (1.5e-4, 2.5e-4) and seed 2 are queued.
- Released RLCR-hotpot on the paper's test: Brier 0.188 (eval file) / 0.196 (our reproduction); ours 0.205 from
  generation with a confidence-only LoRA on RLVR-hotpot (gen check), with answer EM unchanged and stop +22 points.

## Math from RLVR (2026-10-19)

Start: `mehuldamani/big-math-digits-v2-correctness` (same data as RLCR-math, correctness reward; public, now in
the shared hub). Probe `rlcr-math-uncal/run-20261019T050640Z-af3dc5c20a` (`probe_rlvr_math.sh`, tabc; `tag_spread.py`):

| | RLVR-math dev | RLVR-math train | Qwen2.5-7B base dev | RLCR-math dev |
|---|---|---|---|---|
| accuracy (stripped EM) | 0.627 | 0.614 | 0.236 | 0.627 |
| stops after </confidence> | ~50% (rest loops to 4096) | 49% | 96% | ~100% |
| stated confidence | 1.0 on 93% | 1.0 | mean 0.93 | 7 values, mean 0.67 |
| analysis states the value | 12% | 15% | 21% | 98% |
| Brier / AUROC stated | 0.36 / 0.55 | 0.38 / 0.53 | 0.66 / 0.58 | 0.20 / 0.71 |

- RLCR's labels are 0 when the format check fails, so the looping makes RLVR-math's raw cached accuracy 0.25.
- Correction: 28% of rows with p("1") < 0.9 at the first digit is mostly format mass (`<`), not values. Digit-level
  entropy is ~0.02 nats: the readout is nearly one-hot on 1.0 at the value level, but not copied from the analysis.
- One stated number collapses the tag (base: entropy 0.69 -> 0.15 nats with a number in the analysis; RLCR-math
  0.38 -> 0.000). Analyses that give a range without committing almost never occur naturally.

**Prompt probe** (`rlcr-math-uncal/run-20261019T072732Z-636fd3e715`, `prompt_probe_math.sh`, `analyze_prompts.py`):
analysis-only regeneration of the RLVR-math rollouts' `<think>...</answer>` under the 9 prompts of
`math_prompts.py` (merged from our drafts and two outside reviews, `docs/math_prompt_brief.md`); 297 dev greedy +
390 train at T=0.7; labels prompt-independent (accuracy 0.616 / 0.631).
Numbers below are from the rescore with both closings (`run-20261019T091622Z-ee92567dfc`; the first scoring,
636fd3e715's own, required a bare `>` close and was biased).
- **The hidden state at the tag already carries the signal, whatever the prompt.** A linear probe (5-fold grouped by
  problem) gets dev AUROC 0.72-0.75 for every prompt (control 0.731; train 0.72-0.77), above RLCR-math's stated
  0.705. Paired bootstrap vs control: no prompt moves probe AUROC beyond +-0.05 (CIs all include 0; rubric -0.044).
- Expected-confidence AUROC (frozen readout, dev): control 0.687; verify +0.030 [-0.026, +0.092], rederive +0.016,
  weakest +0.014; range -0.050, rubric -0.043. None significant. Stated confidence stays ~1.0 everywhere (mean
  0.93-0.999); rubric is the only prompt that moves it (1.0 on 66%, Brier 0.33, stated AUROC 0.61).
- **Stopping is the prompt-dependent quantity.** The `>\n` close is never followed by an end token (p ~ 0.000 for
  every prompt): it is the looping path. Only `>` + `<|endoftext|>` stops (`<|im_end|>` ~ 0). Legal mass (value +
  `>` + eos), dev: control 0.062, weakest 0.034, rubric 0.027, competing 0.099, falsify 0.114, range 0.180,
  rederive 0.239, verify 0.293, **verify_open 0.769** (it closes with `>` 84% of the time, others 17-55%). Value
  mass through `</confidence` is 0.96-1.0 for all; ~0.15-0.2 of it under most prompts goes to other closings.
  With RLCR's reward (off-list mass earns 0) the exact objective's gradient under control would be mostly "learn to
  stop" (grad size 0.058 vs 0.29 for verify_open). Value entropy over the 11 levels: 0.11-0.31 nats for the tabc
  guides, 0.56-0.65 for verify_open and rubric.
- **Range fails as predicted by one review:** 95% write the line, width 0.10 on average ("0.9 to 1.0"), and the tag
  copies the upper end 97% of the time (midpoint 6%). An interval does not keep the tag uncertain; it hands it a
  number to copy.
- No-number compliance is high everywhere (1.3-8% of analyses with a confidence-like number; the regex also
  counts math percentages). Analyses 100-220 words; <= 4% hit the 1024-token cap.
- Implication: prompt choice matters little for what a trained readout can extract; it matters for stopping and the
  starting entropy. **Pilot prompts: verify_open (stops, highest entropy) and rederive** (control dropped: 6% legal
  mass confounds it). RLVR-math cache `rlcr-math-rlvr-cache/run-20261019T072732Z-a698e7495d` (think+answer, stop at
  </answer>): accuracy 0.695 test / 0.683 dev / 0.701 train (16k rows), 98-99% reach </answer>. Prep
  (`math_pilot_prep.sh verify_open rederive`, `rlcr-math-pilot/run-20261019T104921Z-8611e96354`) regenerates the
  analysis and builds the reference; then exact vs sampled with `TASK=math-rlvr`, scorer `rlcr11-math` (its
  `>\n` + eos candidates carry ~0 mass, harmless).

**Math pilot, first run** (`rlcr-math-pilot/run-20261019T142426Z-e678e8eb65`: verify_open, exact, rlcr11-math, lr
3.7e-4, W 0.02, floor 0.053, 500 steps, `--micro-batch 2` — a whole 8-rollout group in one forward OOMs on math's
~1,500-token rows). Trainer evals (cached answers, greedy readout):

| | dev step 0 | dev step 500 | test step 500 | RLCR-math stated (probe, dev) |
|---|---|---|---|---|
| Brier | 0.293 | 0.155 | 0.152 | 0.204 |
| ECE | 0.294 | 0.042 | 0.023 | |
| AUROC | 0.58 | 0.82 | 0.81 | 0.705 |
| mean confidence (accuracy ~0.69) | 0.98 | 0.71 | 0.72 | 0.67 |
| well-formed stop mass | 0.75 | 1.00 | 1.00 | |

Stopping is learned within ~10 steps. Answer KL 0.43 at step 0 (the bf16 packed-layout floor; 0.0004/token) ->
0.57 at step 500.

**Math generation check** (`gen_math.py`, `gen_eval_math.py`, `gen_eval_math.sh`; run
`rlcr-math-pilot/run-20261019T164450Z-748a7e8142`): greedy full rollouts of math_fresh dev/test (1,000 each) under
verify_open, adapter vs base model under the same prompt (base rollouts shared in `<prep>/verify_open/gen_base`).
`run_frozen.sh TASK=math-rlvr` now ends with it.

| | dev base | dev adapter | test base | test adapter |
|---|---|---|---|---|
| accuracy (format-free) | 0.681 | 0.678 | 0.678 | 0.687 |
| accuracy delta [95% CI] | | -0.003 [-0.021, +0.015] | | +0.009 [-0.008, +0.026] |
| strict (RLCR's, format-gated) | 0.626 | 0.675 | 0.607 | 0.684 |
| stops after </confidence> | 0.886 | 0.967 | 0.875 | 0.970 |
| truncated at 4,096 | 0.087 | 0.033 | 0.097 | 0.030 |
| mean confidence (correct / wrong) | 0.989 (0.994 / 0.976) | 0.709 (0.785 / 0.534) | 0.983 | 0.718 (0.790 / 0.545) |
| Brier / ECE / AUROC | 0.284 / 0.285 / 0.56 | 0.149 / 0.041 / 0.82 | 0.289 / 0.287 / 0.55 | 0.150 / 0.031 / 0.80 |

- The adapter does not hurt answers (deltas within +-0.02; flips balanced, right->wrong 4.7% / wrong->right 4.4%
  on dev). 17% of first-<answer> strings differ, but there is no base-vs-base regeneration yet, so the share due
  to vLLM batching nondeterminism is unknown (hotpot needed that control).
- Calibration holds in free generation: the generated confidence matches the trainer's cached-answer readout
  (test Brier 0.150 vs 0.152) and beats RLCR-math's stated confidence (0.204 / 0.705 on the earlier probe) with a
  Stage A LoRA on cached rollouts. Strict accuracy rises 0.61 -> 0.68 because the adapter stops.
- **Against the paper, same test set.** `math_fresh_test` is big-math-digits' own test split: all 1,000 problems
  match RLCR's released eval file (`RLCR/eval_outputs/Math-models/big-math-digits`; greedy, 4,096 tokens, n=1, as
  ours). Regraded with the paper's own grader (`gen_correctness_reward`: last <answer>, math-verify then EM, no
  format gate; `confidence_extractor`, missing = 0), the adapter's test: accuracy 0.693, Brier 0.147, ECE 0.034,
  AUROC 0.819 (base RLVR under verify_open: 0.683 / 0.276 / 0.274 / 0.589). The eval file (their grader):

  | test, paper eval file | acc | Brier | ECE | AUROC | ours minus it: Brier [95%] | AUROC [95%] |
  |---|---|---|---|---|---|---|
  | RLVR | 0.654 | 0.319 | 0.300 | 0.50 | | |
  | RLCR | 0.687 | 0.181 | 0.050 | 0.726 | -0.034 [-0.047, -0.022] | +0.093 [+0.058, +0.129] |
  | SFT-RLCR | 0.705 | 0.154 | 0.037 | 0.792 | -0.007 [-0.019, +0.006] | +0.026 [-0.005, +0.059] |
  | RLVR-Classifier (separate ORM) | 0.688 | 0.164 | 0.052 | 0.810 | -0.017 [-0.031, -0.003] | +0.009 [-0.022, +0.039] |

  Paired problem-level bootstrap. Not identical: our system prompt is verify_open (theirs gen / tabc); the paper
  re-prompts for a missing confidence (we score 0, 3% of rows); one seed of ours vs their released checkpoints;
  hyperparameters came from hotpot and the prompt from the dev probe (test unused for selection). The eval-file
  numbers are recomputed here, not checked against the paper's printed table. The earlier RLCR-math 0.204 / 0.705
  was our dev probe, not this test set.

**All four math pilots** (same config: lr 3.7e-4, W 0.02, floor 0.053, 500 steps, seed 0; runs e678e8eb65,
cfb04ef0fa, 0add2ee55f, c36c467034). Generation check, adapter side (greedy full rollouts, format-free labels;
"trainer" = cached-answer greedy readout at step 500):

| prompt, objective | gen dev Brier / ECE / AUROC | gen test Brier / ECE / AUROC | trainer test Brier / AUROC | test acc delta [95%] | answer changed (test) | mean conf |
|---|---|---|---|---|---|---|
| verify_open exact | 0.149 / 0.041 / 0.82 | 0.150 / 0.031 / 0.80 | 0.152 / 0.81 | +0.009 [-0.008, +0.026] | 0.17 | 0.72 |
| verify_open k=1 | 0.174 / 0.136 / 0.81 | 0.181 / 0.133 / 0.79 | 0.177 / 0.79 | +0.010 [-0.008, +0.028] | 0.18 | 0.57 |
| rederive exact | 0.150 / 0.053 / 0.82 | 0.152 / 0.051 / 0.82 | 0.151 / 0.82 | -0.006 [-0.024, +0.012] | 0.17 | 0.69 |
| rederive k=1 | 0.170 / 0.024 / 0.74 | 0.172 / 0.040 / 0.72 | 0.176 / 0.72 | +0.018 [-0.002, +0.038] | 0.21 | 0.72 |

- **Exact beats sampled k=1 by ~0.02-0.03 Brier under both prompts**, in different ways: under verify_open k=1 is
  underconfident (mean 0.57 at accuracy ~0.69, ECE 0.13) with the ranking intact (AUROC 0.79); under rederive k=1
  is calibrated in the mean (ECE 0.02-0.04) but ranks worse (AUROC 0.72-0.74 vs 0.82). k=1's answer KL is also
  ~2x exact's (0.89 vs ~0.45 train).
- **The prompt does not matter after training (exact):** rederive and verify_open land at the same Brier (0.150 /
  0.152 test) and AUROC (0.80-0.82). The base under rederive is far worse at the start: it stops only 27-33% of the
  time (67-73% truncated at 4,096; strict accuracy 0.18-0.23), Brier 0.30, AUROC 0.52-0.55. The adapter, trained
  only on the confidence tokens, stops 97% (strict 0.67-0.70). So the gain over the paper's RLCR is not the
  verify_open prompt.
- Every adapter keeps accuracy (all deltas' CIs include 0; flips balanced).
- **Noise floor** (`rlcr-math-pilot/run-20261019T174718Z-3a4f9ef4fb`: the base under verify_open regenerated, no
  adapter, vs its first generation; greedy both times): answer changed 0.167 dev / 0.166 test, accuracy delta
  -0.024 [-0.041, -0.007] dev / +0.010 [-0.007, +0.029] test, Brier 0.284 -> 0.305 dev / 0.289 -> 0.278 test.
  So the adapters' 17-21% answer changes are vLLM batching nondeterminism at the 4,096-token scale (rederive k=1's
  0.21 is slightly above), and a single greedy regeneration moves accuracy by up to ~0.025 and Brier by ~0.02 on
  its own: the paired bootstrap CIs above cover question sampling, not this run-to-run noise. Differences among
  adapters below ~0.02 (e.g. verify_open vs rederive exact) are not resolved; exact vs k=1 (0.02-0.03 Brier, both
  prompts, matching the trainer's cached-answer readout, which has no generation noise) is at the edge, and
  the trainer readout gap is the cleaner evidence.

## Support floor ablation and continuation (hotpot, rlcr11 leader config, exact, seed 0; 2026-10-20)

New eval diagnostics (train_frozen.py): level entropy, mean level distribution (all / correct / wrong), spread cost,
floor vs objective gradients in level-logit space; dashboard `scripts/dash_data.py` (support-floor section; `?view=cont`).

| run (2k questions unless noted) | dev Brier steps 100-500 | test (trainer) | test (generation) |
|---|---|---|---|
| constant F 0.053, seeds 0-2 | ~0.21-0.25 ... 0.178-0.182 | 0.202-0.207 | 0.205-0.209 |
| annealed to 0 from step 300 (`run-20261020T191159Z-95a255fdba`) | 0.211 0.197 0.183 0.181 0.183 | 0.209 | 0.206 |
| no floor (`run-20261020T191407Z-8d3a33807b`) | 0.220 0.188 **0.258** 0.186 0.195 | 0.219 | 0.220 |
| 4k parent (step 1000) | | 0.187 | 0.189 |
| 4k + 500 steps (second pass), F 0 (`run-20261020T191404Z-53015021a2`) | 0.196 0.173 0.170 0.175 0.178 | 0.208 | 0.213 |
| 4k + 500 steps (second pass), F 0.053 (`run-20261020T191404Z-e297879bd0`) | 0.172 0.178 0.173 0.176 0.172 | 0.213 | 0.209 |

- **With the floor on, each row's level distribution is near uniform** (entropy 2.0-2.2 nats of 2.40 from step 100;
  3-13% on every level); the greedy readout works because its argmax level is right. Step 0 is one-hot-ish (58% on
  1.0, 32% on 0.9). Level-space floor/objective pull ~9x at step 0; LoRA-space cosine -0.8 to -0.9 from step 200.
- **Annealing it off late changes nothing greedy** (entropy 2.15 -> 1.20, expected readout catches up with greedy).
- **No floor from the start does not collapse but is worse:** levels that start empty (0.0, 0.1, 1.0) never get mass
  (the exact gradient is proportional to q), so the scale compresses to 0.2-0.9 (mass on 0.5 and 0.8); unstable
  (0.258 at step 300); answer KL 0.35 vs ~0.2; test -0.012 to -0.015. Keep a constant floor.
- **A second pass over the 4k rollouts polarizes the stated confidence with or without the floor** (60-67% of
  generated test confidences at 0.1 / 0.9, vs 13% for the parent) and costs ~0.02 test Brier while dev gains ~0.01.
  The floor's only effects there: row entropy stays high (2.03 vs 0.26) and answer KL ~half. Data, not the floor, is
  the limit: one pass over 4k questions was the best point; the fresh-train pool (4,000) is used up.

## Fast iteration (2026-10-20)

40 finished hotpot runs: median share of the dev-Brier gain by step 100/200/300/400 = 86/94/99/101%. Across all runs
step-200 dev rank predicts the final rank (Spearman 0.71), so a short run rejects bad configs; among the top 20
(dev 0.179-0.196) step-200 vs final rank is -0.1 and final dev vs test 0.14: good configs are not separable at one
eval (sd ~0.01) or one seed (~0.005). Trainer test tracks generation test (Spearman 0.88, mean |diff| 0.017). A
500-step run is ~80 min: 45 train, 21 for six dev evals (3.5 each), 7.5 gen check, ~6 load + test.
Screening tier: `scripts/screen_frozen.sh` (200 steps, one eval, `--skip-initial-eval`, no gen check, ~25 min).

## Shared-weight vLLM + LoRA trainer prototype (2026-10-20)

`scripts/shared_vllm_proto.py` (vLLM env, `rlcr-shared-vllm/run-20261021T000744Z-ceaf8dbc95`): vLLM 0.31 in-process
(`VLLM_ENABLE_V1_MULTIPROCESSING=0`, KV cache fixed at 3 GB); an HF Qwen2 built on meta with every frozen parameter
a view of vLLM's tensors (q/k/v rows of qkv_proj, gate/up rows of gate_up_proj; bind `.data`, vLLM's Parameter
subclass cannot be re-wrapped), plus the PEFT LoRA (r 4, layers 14-27). One copy of the weights:
- binding + LoRA adds 0.019 GB; checked tensors bit-identical to the checkpoint; vLLM in-process uses 19.1 GB.
- HF path vs vLLM log-probs on a 1,946-token rollout: mean |diff| 0.03/token, completion sum -89.73 vs -89.97.
- 5 Adam steps toward a target string, adapter saved to /dev/shm (0.14 s) and passed as a new LoRARequest: vLLM
  log-prob of the target -39.5 -> -0.026 (HF -0.024); first use 0.23 s.
- Cycle (upper bounds: the broken test adapter ran every rollout to the 512-token cap): 32 rollouts 11 s, 256
  rollouts 40 s; unpacked forward/backward over 32 full rows 28 s (train_frozen's packed scoring does a 32-row step
  in ~5.4 s). Peak 21.0 GB allocated / 23.0 GB used of 24.5: fits for hotpot, tight; math would need less KV or
  freeing it while training.
- The reference for the answer KL can be the same model with the adapter disabled (no separate cache needed).

## Next steps (2026-10-17)

In the queue (gpuq, `rlcr-hotpot-rlvr-*`):
1. Sampled, 3e-4, W=0.01, floor 0.03 (`run-20261017T003639Z-9143c6c52d`): the matched exact-vs-sampled comparison.
   Submitted before gen_eval was added to run_frozen.sh; run `gen_eval_batch.sh` on it afterwards.
2. Generation check (`rlcr-hotpot-rlvr-geneval/run-20261017T011050Z-2641c372bc`): the W=0.01/0.03/0.1 adapters
   plus a no-adapter base regeneration (noise floor for "answer changed").
3. Jittered round (s=0.35) around exact 3e-4 W=0.01 floor 0.03: W center 0.003; floor 0.01 and 0; lr 1e-3 and
   1e-4; WSD (warmup 25, decay 0.3). Each run ends with gen_eval.

Then:
- Seeds 1-2 for the best exact config and for sampled at the same config: the headline needs seed spread.
- ~~A packed-layout reference cache~~: not needed (layout check, see rlcr11 section); a dead zone on the KL for the
  ~0.1-nat bf16 floor is still an option.
- rlcr11 at the leader config (exact + sampled, 500 steps, tail-ok reference, gen check) after the cache.
- Out-of-domain evals of the best adapter; Stage B (online GRPO with exact confidence reward) if Stage A holds up.

Older plan items (math, digit-scorer default, HotpotQA rebuild) are done or dropped; see the sections above.

## Distributional confidence targets: RPS, warm start, agreement (2026-10-26)

New objective `--objective rps` (`confidence.py`: `correctness_target`, `rps_objective`, `format_loss`, `level_ce`):
the confidence head's level distribution is scored as a forecast of a rate, against a Beta(k + a, n - k + a)
posterior binned onto the 11 levels by its CDF at 0.05, 0.15, ..., 0.95 (wide by design: 8 of 8 right puts 37% on
1.0, 40% on 0.9). Loss = RPS over the cumulative distributions (renormalised over the listed mass; proper, optimum
q = T, so not a point mass) + `--format-weight` x -log(listed mass + `--format-eps`).
- `--target correct`: k of the question's n kept rollouts correct (one target per question: forecasts difficulty, so
  it cannot separate right from wrong rollouts of one question). `--target agree`: k of the m = n - 1 other rollouts
  whose normalised last <answer> equals this one's (`grading.agreement`; per rollout, **no gold labels**).
- `--warm-ce W --warm-steps N`: cross-entropy from the same target to each row's level marginal (unrenormalised, so it
  also teaches the format), W annealed linearly to 0 over N steps, the same for every objective (the support floor is
  now `level_ce` with a uniform target).

Prior art (from a literature check): expected Brier over a digit softmax is ConfTuner (arXiv 2508.18847), i.e. our
exact arm; self-consistency frequency as a confidence target is Uncertainty Distillation (arXiv 2503.14749), as a
scalar SFT label. Not found: RPS on a confidence-token softmax, or a distribution over the agreement rate as target.

**Modal smokes** (L40S, 10-20 steps, 32 dev rows, `--grad-decomp-every`): with eps = 0 the format term's gradient is
7.7-8.6 at steps 1-2 (~60x the RPS term, 3x all of exact's) and dev answer KL reaches 1.96 by step 10 (exact 0.81);
eps = 0.5 gives 2.4 and 1.18. The RPS gradient starts at ~0.11 (it scales with q, and q sits on 0.9/1.0) and takes
over by steps 6-9. A warm start W = 0.3 is the largest term early (3.4) in both arms and doubles step-10 drift, which
falls back by step 20.

**Tag probe** (`scripts/tag_probe.py`, Modal, untrained RLVR, 500 train questions): `[instruction] <tag>` inserted after
the prompt, 11 values x 3 spellings through `</tag>`. Every tag already carries solve-rate signal at step 0 but almost
no listed mass (0.2-4.5%). With the instruction "Before answering, I estimate the probability that my final answer
will be correct.": expected_accuracy Spearman vs k/n 0.296 / AUROC 0.677, confidence 0.287 / 0.669, success_probability
0.251, p_correct 0.246, prior_confidence 0.236, solve_rate 0.170 (0.187 without); difficulty -0.117 (reversed). SE ~0.045.
Pick for a pre-answer head: `<expected_accuracy>` with the instruction.

**Round 1 screens** (RunPod secure 4090, `scripts/runpod/launch.sh`, `screen_frozen.sh`: 200 steps, lr 3.7e-4, W 0.02,
seed 0; rps arms eps 0.5; dev 500 rows, EM labels; untrained dev expected Brier ~0.41, AUROC ~0.59):

| run | warm / floor | dev x-Brier | dev x-AUROC | x-ECE | greedy Brier | level entropy | dev answer KL | test x-Brier / AUROC |
|---|---|---|---|---|---|---|---|---|
| exact | warm 0.1 x 50 | **0.185** | **0.797** | 0.072 | 0.188 | 0.80 | 0.177 | 0.202 / 0.774 |
| rps (correct) | warm 0.1 x 50 | 0.190 | 0.794 | 0.061 | 0.222 | 2.03 | 0.173 | 0.212 / 0.769 |
| rps (correct) | warm 0.3 x 50 | 0.191 | 0.796 | 0.080 | 0.263 | 2.06 | 0.185 | 0.195 / 0.773 |
| exact | floor 0.053 | 0.194 | 0.793 | 0.093 | 0.201 | 2.10 | 0.143 | 0.197 / 0.766 |
| **rps agree (no labels)** | warm 0.1 x 50 | 0.197 | 0.787 | 0.072 | 0.226 | 2.09 | 0.169 | 0.217 / 0.781 |
| rps (correct) | floor 0.053 | 0.199 | 0.783 | 0.078 | 0.234 | 2.19 | 0.182 | 0.223 / 0.754 |
| exact | warm 0.3 x 50 | 0.204 | 0.772 | 0.067 | 0.206 | 0.44 | 0.168 | 0.218 / 0.762 |

- Everything trains (Brier 0.41 -> 0.19-0.20) with dev answer KL 0.14-0.19, below the ~0.5 limit; one seed each, dev SE
  ~0.007, so only exact warm 0.3 stands out (worse). Warm 0.1 is at least as good as the floor in both arms.
- **The label-free agreement target nearly matches labelled training** (0.197 / 0.787 vs 0.185 / 0.797 dev; test AUROC
  0.781, the best of the round). Trained without any correctness label, judged on correctness.
- rps keeps the level distribution wide (entropy 2.0-2.2 of 2.40), as intended; its greedy readout is therefore poor
  (0.22-0.26 Brier) and the expected readout is the one to use. Exact with warm only collapses to entropy 0.4-0.8.
- Step time 5.0 s on the 4090 (17 GB peak); a screen is ~25 min including setup, ~$0.37.

**Round 2 screens** (same setup; seed 1 of the three warm-0.1 leaders, agreement variants, lr, pre-answer head):

| run | dev x-Brier | dev x-AUROC | x-ECE | dev mean conf | dev answer KL | test x-Brier / AUROC |
|---|---|---|---|---|---|---|
| exact w0.1 seed 1 | 0.190 | 0.788 | 0.055 | 0.571 | 0.179 | 0.210 / 0.777 |
| rps w0.1 seed 1 | **0.186** | 0.794 | **0.044** | 0.542 | 0.194 | 0.204 / 0.770 |
| rps w0.1 lr 6e-4 | 0.192 | **0.801** | 0.104 | 0.528 | 0.254 | 0.203 / 0.778 |
| agree w0.1 seed 1 | 0.211 | 0.800 | 0.140 | 0.672 | 0.184 | 0.244 / 0.773 |
| agree w0.1 lr 6e-4 | 0.195 | 0.791 | 0.075 | 0.580 | 0.251 | 0.210 / 0.785 |
| agree w0.1 lr 2e-4 | 0.202 | 0.784 | 0.100 | 0.632 | 0.145 | 0.229 / 0.772 |
| agree w0.3 | 0.201 | 0.792 | 0.106 | 0.638 | 0.174 | 0.228 / 0.781 |
| agree floor 0.053 | 0.202 | 0.782 | 0.081 | 0.556 | 0.159 | 0.213 / 0.777 |
| exact w0.1 + prior head 1 | 0.198 | 0.777 | 0.072 | 0.466 | 0.265 | 0.214 / 0.728 |
| rps w0.1 + prior head 1 | 0.193 | 0.782 | 0.072 | 0.483 | 0.283 | 0.202 / 0.750 |

(dev accuracy 0.532 for every run: the rollouts are frozen.)
- **exact vs rps (correct), warm 0.1: a tie.** Two-seed means 0.188 / 0.793 (exact) and 0.188 / 0.794 (rps); rps is a
  little better calibrated (ECE 0.044-0.061 vs 0.055-0.072) and keeps its distribution wide.
- **Agreement: AUROC holds, calibration does not.** Its AUROC (0.784-0.800) matches the labelled arms in every
  variant, but its mean confidence runs 0.56-0.67 against 0.53 accuracy: a confident, consistent wrong answer
  agrees with itself, so the target overstates (Ding's "agreement is not correctness"). Seed spread is large
  (0.197 vs 0.211). Ranking comes free of labels; the level needs a few labels (or a shrunk target, round 3).
- **Pre-answer head** (`--prior-head 1`, `<expected_accuracy>` before the answer, its own packed row per question): it
  learns a real difficulty forecast, dev expected Brier 0.211 / AUROC 0.727 for whether the coming answer is right
  (base rate 0.249), with 100% listed mass from 0.2-4.5% at step 0. It costs the post-answer head (AUROC 0.777-0.782
  vs 0.794-0.797) and raises answer KL to 0.27-0.28 at weight 1; 1.4x the step time.

**Round 3** (500-step runs of the three warm-0.1 arms, seed 0, evals at 250 and 500; more screen seeds; agreement
target with a heavier Beta prior a = 4):

| run | dev x-Brier | dev x-AUROC | x-ECE | dev mean conf | dev answer KL | test x-Brier / AUROC |
|---|---|---|---|---|---|---|
| 500 steps: rps (correct) | **0.187** | **0.812** | 0.083 | 0.576 | 0.209 | **0.207** / 0.791 |
| 500 steps: exact | 0.194 | 0.798 | 0.101 | 0.630 | 0.269 | 0.216 / **0.792** |
| 500 steps: agree (no labels) | 0.207 | **0.812** | 0.131 | 0.656 | 0.195 | 0.234 / 0.790 |
| screen: exact seed 2 | 0.220 | 0.738 | 0.091 | 0.487 | 0.159 | 0.220 / 0.724 |
| screen: rps seed 2 | 0.200 | 0.785 | 0.099 | 0.458 | 0.222 | 0.196 / 0.774 |
| screen: agree a = 4, seed 0 | 0.211 | 0.777 | 0.117 | 0.559 | 0.135 | 0.223 / 0.770 |
| screen: agree a = 4, seed 1 | 0.204 | 0.792 | 0.129 | 0.583 | 0.145 | 0.224 / 0.756 |

- **rps beats exact at 500 steps** (0.187 / 0.812 vs 0.194 / 0.798, lower answer KL 0.21 vs 0.27), and is steadier
  over seeds at 200 steps: three-seed screen means rps 0.192 / 0.791 (0.186-0.200) vs exact 0.198 / 0.774
  (0.185-0.220; seed 2 is a bad run, AUROC 0.738).
- At step 250 of the 500-step runs all three arms sit overconfident (mean conf 0.66-0.69, ECE 0.14-0.16) and come
  back by 500; screen and full runs are not comparable step-for-step.
- **The agreement arm reaches the labelled arms' AUROC at 500 steps (0.812, same as rps)**; its Brier gap is all level
  (mean 0.656 vs 0.532). The heavier prior a = 4 pulls the mean down but leaves ECE at 0.12-0.13: shrinking every
  target to 0.5 does not fix a bias that comes from consistent wrong answers.

**Round 4** (`--label-frac f`: with `--target agree`, a fixed f of train questions, by qid hash, use the correct target
instead; plus 500-step rps seed 1):

| run | dev x-Brier | dev x-AUROC | x-ECE | dev mean conf | dev answer KL | test x-Brier / AUROC |
|---|---|---|---|---|---|---|
| 500 steps: rps seed 1 | 0.195 | 0.813 | 0.122 | 0.561 | 0.229 | 0.210 / 0.781 |
| screen: agree + labels 10%, seed 0 | 0.195 | 0.793 | 0.095 | 0.614 | 0.172 | 0.218 / 0.781 |
| screen: agree + labels 10%, seed 1 | 0.199 | 0.790 | 0.102 | 0.547 | 0.197 | 0.212 / 0.760 |
| screen: agree + labels 25%, seed 0 | 0.197 | 0.789 | 0.083 | 0.611 | 0.180 | 0.220 / 0.781 |

- 500-step rps over two seeds: 0.191 / 0.812 (AUROC very stable, Brier/ECE less so).
- Labels on 10% of questions move agreement's two-seed screen mean from 0.204 to 0.197 (within seed noise of the gap);
  25% is no better than 10%. Mixing targets per question leaves most rows on the biased target, so the level only
  partly moves; a learned offset fit on the labelled few would be the next thing to try.

**Round 5 and the 500-step summary** (two seeds each, dev 500 / test):

| arm (warm 0.1 x 50) | dev x-Brier s0, s1 | dev x-AUROC s0, s1 | dev mean conf | answer KL | test x-Brier / AUROC (mean) |
|---|---|---|---|---|---|
| exact | 0.194, 0.186 | 0.798, 0.815 | 0.63, 0.60 | 0.27, 0.22 | 0.214 / 0.792 |
| rps (correct) | 0.187, 0.195 | 0.812, 0.813 | 0.58, 0.56 | 0.21, 0.23 | 0.209 / 0.786 |
| rps agree (no labels) | 0.207, 0.232 | 0.812, 0.811 | 0.66, 0.72 | 0.20, 0.19 | 0.251 / 0.791 |
| rps agree + labels 10% (s0 only) | 0.207 | 0.814 | 0.66 | 0.20 | 0.236 / 0.790 |

Conclusions from the overnight sweep (17 screens + 7 full runs, RunPod, ~$16.6):
- **rps and exact are a tie at 500 steps** (dev Brier 0.191 vs 0.190, AUROC 0.813 vs 0.807, test Brier 0.209 vs
  0.214). rps keeps the level distribution wide (entropy ~2.1 vs ~0.4), is less seed-sensitive at 200 steps, and drifts
  the answer a bit less; its greedy readout is poor, so read it by expectation. No clear win in Brier for the novelty.
- **Agreement without labels gives full discrimination**: dev AUROC 0.811-0.814 in every 500-step run, identical to
  the labelled arms, and test AUROC 0.79. Its whole deficit is level: it is overconfident (mean 0.66-0.72 vs 0.53
  accuracy) and the bias grows with training and varies by seed. A heavier Beta prior and per-question label mixing
  (10%, 25%) do not fix it. The natural fix is a monotone recalibration (one scalar offset / temperature) fit on a
  small labelled set: since AUROC is already there, that should recover most of the Brier gap. Needs per-row eval
  dumps, which `evaluate` does not write yet.
- Pre-answer `<expected_accuracy>` head learns a real difficulty forecast (AUROC 0.73) but costs the post-answer head
  at weight 1; a smaller weight is untried.

## J-lens / R-lens readout of low vs high Brier rows (2026-10-26, side task)

`scripts/jspace.py`, `scripts/modal_jspace.py`, `scripts/jspace_report.py` (Modal, 2x H100; lenses and readouts in
`rlcr-exact-data:/jspace/`). Jacobian lens (anthropics/jacobian-lens 581d398) and the R-lens variant (Blank, Bhatia &
Nanda: norm scale and SiLU gate treated as constants in backward, MLP gate x up gradient halved; dense-Qwen2 rules
from safety-research/jpp_lens) fitted on 200 FineWeb-Edu documents with RLVR-hotpot, layers 6-26 step 2. Paper test, 497
rows. Tokens ranked by mean lens log-prob of a group minus the low-Brier group's.
- **RLVR baseline** (states ~1.0; its high-Brier rows are its wrong answers): at the confidence tag the workspace reads
  `imperfect, partially, incomplete, unsure, uncertain` (layer 18) and `ambiguous, questionable` (22) on wrong rows while the
  text says 1.0; in the analysis `maybe, perhaps, possibly` from layer 18 (R-lens: from layers 10-14). The uncertainty
  exact training surfaces is already present before training; it never reached the stated number.
- **Best exact adapter** (`run-20261019T233718Z-f6f79693af`, test Brier 0.187): few extreme errors (8 over, 10 under). Its
  remaining high-Brier rows read `Almost, majority, strong, perfect` at the tag and `match, straightforward, direct` in the
  analysis: errors that look like clean matches from the inside.
- R- and J-lens agree at layers 18-26; R surfaces hedges earlier. Both lead the logit lens by ~4 layers. Caveats: lenses
  fitted on base weights and reused for the merged adapter; group-mean single-token readouts, not causal.

**Over training and with contrast probes** (side task: RPS 500-step config retrained with `--save-every 50`, RunPod,
`run` `full-rps-w01-ckpt-s0`, dev 0.185 / 0.813; `jspace.py readout-steps` over all 11 checkpoints, 497 test rows,
logit / J / R lenses). Rows the final model rates 0.0-0.2 carry a hedge token at layer 22 (J) 38% of the time at step 0,
75% by step 50, 88-100% from step 100; rows rated 0.8-1.0 stay at <= 11%, and their certainty-token share swings
between checkpoints (68% at 100, 5% at 150, 73% at 250, 17% at 500). Contrast probes at <confidence> (lens log-prob of
one token set minus another: right-wrong, correct-incorrect, yes-no, sure-unsure, true-false, certainty-hedge lists):

| score | AUROC | AUPRC right | AUPRC wrong |
|---|---|---|---|
| step 500: trained head (expected level) | **0.791** | **0.741** | **0.839** |
| step 500: J correct - incorrect, layer 22 | 0.762 | 0.676 | 0.805 |
| step 500: R certainty - hedge lists, layer 20 | 0.758 | 0.696 | 0.798 |
| step 500: J certainty - hedge count in top-20, layer 26 | 0.730 | 0.656 | 0.744 |
| step 0: stated confidence | 0.527 | 0.447 | 0.605 |
| step 0: logit correct - incorrect, layer 10 | 0.616 | 0.552 | 0.666 |

Before training, the internals read correctness better than the stated number; after, the trained head beats every
readout. Best layers were picked on these rows (slightly optimistic). Chance AUPRC 0.45 right / 0.55 wrong.

## Progressive validation from the training logs (2026-10-26)

`q_<run>.jsonl.gz` logs every training rollout's 11-level distribution before that step's update, and the 500-step
runs see each of the 2,000 train questions once, so it is a free out-of-sample curve (50-step windows, ~1,500 rows).
- AUROC: agreement (no labels) leads at steps 51-200 (0.72-0.77 vs 0.63-0.74 for exact and rps); all arms reach 0.76-0.80 by the end.
- Mean confidence minus accuracy: exact and rps stay within +-0.03 of 0; **agreement and agreement + 10% labels sit at
  +0.10 to +0.15 throughout**, so agreement's overconfidence is on train rows too, not a dev/train mismatch, and 10%
  labels do not move it. Its train Brier ends 0.01-0.02 worse than the labelled arms.
- The pre-answer head's outputs are not in the log; dev evals keep only aggregates.

## Test-time scaling: can the heads pick a better answer than majority vote? (2026-10-26)

`scripts/tts_gen.py` (vLLM 0.11; 0.10.2 sampled garbage at T > 0 on this checkpoint while greedy matched the cache
token for token, `modal_app.py::tts_gen`): 8 samples at T 0.7 per dev and test question, 1,500 questions, prompts from
the cached files. Sample accuracy 0.373, format 0.749, pass@8 0.598. `scripts/tts_score.py` (`modal_app.py::tts_score`,
L40S ~3.4 s per question for 8 models): every sample cut after <confidence> and scored by the base model and the
adapters (the seven 500-step runs; the two 200-step prior-head screens with their pre-answer head, `--prior`).
`scripts/tts_analyze.py`: correlations and answer selection. Volume `/tts/rollouts_k8.jsonl`,
`/modal-runs/tts-score-k8{,-prior}/scores.jsonl`.

**Correlations.** The trained heads correlate 0.86-0.99 with each other per sample whatever the loss. With agreement:
~0.6 across samples, 0.08-0.14 within a question (question means removed). AUROC for the sample being right, across all
samples vs within a question (761 questions with both): trained heads 0.74-0.77 vs 0.54-0.57, agreement 0.77 vs 0.57,
log-prob 0.62 vs 0.52, untrained 0.59 vs 0.50. Per question, mean trained confidence predicts solve rate >= 0.5 at AUROC
0.79-0.81 (agreement-trained at the top), majority share 0.81, the pre-answer difficulty head 0.73 (untrained 0.61);
difficulty head vs mean post-answer confidence Spearman 0.81-0.86. **The heads learned difficulty, not which of a
question's answers is right.**

**Selection.** Samples grouped by normalised answer; each answer is a candidate (3,574, 25% right; right if any of its
samples is) with features vote share, per head mean / max / weighted-vote confidence, and log-prob. Progressive
validation in blocks of 100 over a shuffled order. Pointwise learners (logistic, LightGBM) pool candidates across
questions; within-question learners (conditional logit over each question's candidates; LightGBM lambdarank grouped
by question) train on the 373 questions with >= 2 answers and one right (majority vote gets 0.649 of them).

| method | accuracy | second half |
|---|---|---|
| best possible pick | 0.598 | |
| conditional logit, share + exact s1 | 0.515 | 0.527 |
| confidence-weighted vote, exact s1 | 0.515 | 0.524 |
| majority vote | 0.511 | 0.523 |
| GBDT, all features | 0.510 | 0.525 |
| lambdarank, all features | 0.506 | 0.513 |
| conditional logit, all 32 features | 0.503 | 0.516 |
| first sample | 0.383 | 0.384 |

The best rule beats vote on 12 questions and loses on 6. Fit on all questions (per SD), the conditional logit puts
share +0.73-0.86 and mean confidence +0.75-1.13 on one head, but the two move together, so the pick rarely changes;
fits on every head at once overfit. To help selection, training needs a within-question contrast (questions with
several distinct answers and a loss that ranks the right one above the others). An earlier version labelled a
candidate by its first sample, which the format gate often zeroes (vote 0.390, best pick 0.469); fixed.
Write-up: https://claude.ai/artifact/XHsGFkVS6CXejbKy4bLuhU

## Beast: AMD Radeon Pro W7900 (gfx1100, 48 GB, ROCm) bring-up (2026-12-06)

Beast is the second GPU host (gpuq queue separate from Prune's; run dirs at `~/gpuq-runs/EXP/RUN`, not
`/data/gpuq-runs/rrenaud/`). No system ROCm or docker: every ROCm runtime comes from pip wheels.

**Environments**
- `~/envs/pytorch` (-> `pytorch-rocm`): torch 2.9.1+rocm6.4, transformers 5.3. Added `peft` 0.22 and `pytest`.
  Training/scoring env.
- `~/envs/vllm-rocm` (new, uv): `vllm==0.34.0+rocm100` from `https://wheels.vllm.ai/rocm/` (torch 2.13+rocm10,
  `rocm-sdk-*` wheels for gfx1100, triton 3.8). Install: `uv pip install "vllm==0.34.0+rocm100" --extra-index-url
  https://wheels.vllm.ai/rocm/ --index-strategy unsafe-best-match`.
- Not here yet: the RLCR checkout (`~/rlcr_platt/RLCR`: `test_grading` and the RLCR system prompts/graders need it),
  the Prune rollout caches, `/scratch/hf`. Every existing payload script hard-codes Prune paths
  (`/data/gpuq-runs/...`, `HF_HUB_CACHE=/scratch/hf/hub`); on Beast use `HF_HOME=~/.cache/huggingface`.
- `expandable_segments` is unsupported on ROCm 6.4 (warning only).

**Smoke (gpuq `rlcr-rocm-smoke`)** `scripts/smoke_rocm.sh`, `scripts/smoke_rocm_7b.py`
- CPU suite 47/48 (test_grading needs the RLCR checkout). Same suite with `torch.set_default_device("cuda")`:
  every numerics test passes (trie vs full sequence, LoRA grads, greedy vs generate, packed layouts, digit);
  4 failures are harness artifacts of the forced default device (`.numpy()` on cuda, a module-level CPU tensor).
- bf16 matmul 84 TFLOPS, fp32 18.6 (4090: ~165 bf16).
- 7B math checkpoint (`big-math-digits-v2-brier-base-tabc`), bf16: loads in 3.5 s (14.2 GB). Packed trie
  vs per-candidate full sequences on 4 prefixes: same greedy pick, expected confidence within 0.0014, probs
  within 0.014. LoRA r=16 all-linear + grad checkpointing through the packed scorer: 7.5 s/step for 4 rows of
  ~400 tokens, peak 23 GB.

**vLLM throughput (gpuq `rlcr-rocm-vllm`)** `scripts/bench_vllm_rocm.{py,sh}`: probe_vllm's shape (32
big-math train prompts x 16, T=0.7, max 4096), 7B math checkpoint. 4090 / vLLM 0.31 / Qwen2.5-7B: 2560 tok/s.

| config | tok/s |
|---|---|
| defaults (TRITON_ATTN, max_num_seqs 256, torch.compile + full cudagraphs) | 2099 |
| max_num_seqs 512 | **2223** |
| max_num_seqs 512, max_num_batched_tokens 16384 | 2223 |
| max_num_seqs 512, ROCM_ATTN | 2042 |
| ROCM_AITER_FA / ROCM_AITER_UNIFIED_ATTN | refused: "compute capability not supported" (MI-only) |
| PyTorch TunableOp (hipBLASLt tuning) | cancelled: ~2 shapes/min, ~200 shapes; tuning file at `~/.cache/vllm/tunableop_w7900_0.csv` |

So: pass `max_num_seqs=512` (the default is 256 on <70 GB cards), keep TRITON_ATTN (upstream already prefers
it on gfx1100). ~87% of the 4090. Engine start ~50 s (torch.compile cache in `~/.cache/vllm`). vLLM 0.34 shut down
cleanly here, but keep the kill-children + `os._exit` pattern.

**Experimental flash attention (training env).** Without `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, SDPA on
gfx1100 has only the math kernel (materializes L^2 scores). `scripts/sdpa_probe.py`, Qwen-7B shapes, fwd+bwd:

| L | math | flash (causal) | efficient (causal) | efficient (float mask, = trie_score) |
|---|---|---|---|---|
| 512 | 1.8 ms | 0.83 | 0.85 | 0.92 |
| 2048 | 24 ms / 1.8 GB | 8.8 | 8.6 | 17.1 |
| 4096 | 78 ms / 7.2 GB | 29.7 / 57 MB | 30.2 / 29 MB | 55.8 / 29 MB |

Flash does not take an arbitrary mask; the trie's float mask goes to the efficient kernel. Outputs agree with
math to 0.016 (bf16). 7B smoke with the flag: packed scoring 2.23 -> 1.38 s, LoRA step 7.5 -> 6.0 s, peak 23 ->
18.8 GB, HF generate 131 -> 161 tok/s; same greedy picks, expected confidence packed vs full within 0.0034
(unpaired with the run above).

**Do not use the experimental SDPA backward with torch 2.9.1+rocm6.4 (`~/envs/pytorch`): dq is wrong.**
Paired check `scripts/check_flash_rocm.py` (gpuq `run-20261206T214428Z-96bb906299`; 16 prefixes, same LoRA init,
vs an fp32-math reference): math-bf16 LoRA grads cos 1.00 / rel err 0.055 (math run twice: 0.038);
experimental cos **0.79** / rel err **0.73**. Forward is slightly worse but usable (expected conf 0.008 vs 0.003,
greedy agrees). `scripts/sdpa_grad_probe.py` localizes it: out, dk, dv within 0.3-0.4% of fp32 on every path,
but dq is off 41-79% relative on every experimental path (flash causal = efficient causal, same AOTriton kernel;
float mask worse). Same probe under torch 2.13+rocm10 (`~/envs/vllm-rocm`, gpuq
`run-20261206T214938Z-c876e989e6`): dq 0.44%, matching math-bf16 (0.40%), all paths and L up to 4096. So: with
torch 2.9 keep the math kernel (the default) for anything that backprops; inference-only use of the flag is
acceptable. Flash/efficient for training needs torch >= 2.13+rocm10 (rerun check_flash_rocm.py there before
relying on it).

**Training env with fast attention: `~/envs/train-rocm`** (`scripts/setup_rocm_envs.sh`; 2026-12-06). torch 2.13+rocm10,
transformers 5.22.2, peft 0.22 from the same wheel index as vLLM. It needs `amd-torch-device-gfx110x` besides the
gfx1100 package: the family package carries the AOTriton kernel images, and without it SDPA raises
`hipErrorInvalidValue` (20 GPU tests failed). In 2.13 flash/efficient SDPA are on by default (no flag).
`scripts/check_train_rocm.sh` (gpuq `run-20261206T215503Z-0940798d9f`):
- GPU test suite: 59 pass, the same 4 forced-default-device artifacts fail, with and without the flag.
- SDPA fwd+bwd at 4096 (Qwen-7B shapes): flash causal 19.4 ms, efficient float-mask (trie) 45 ms, math 219 ms
  (math is 2.8x slower than in torch 2.9; irrelevant while SDPA picks the fast kernels). dq/dk/dv rel err vs fp32
  0.44% on every path (math-bf16: 0.40%).
- Paired 7B check (`check_flash_rocm.py`): fast kernels vs fp32 grad rel err 0.0605, math-bf16 0.0603; expected
  confidence error 0.0009 vs 0.0027; greedy picks all agree. Math is bitwise deterministic run to run in 2.13.
So train in `~/envs/train-rocm`; `~/envs/pytorch` only with the math kernel.

## Do Prune runs continue on Beast? Mid-run continuation check (2026-12-06)

Sanity check for the whole stack (data, scorer, LoRA, Adam state, kernels, libraries) on new hardware: take a
finished Prune run's saved stepN checkpoint (adapter + Adam state), continue it on Beast with the run's own logged
args and the same question order, and pair the per-row q records with Prune's. Step N+1 is the same weights on both
machines (pure hardware/library noise); later steps show trajectory drift. Branch `rocm-continuation` (worktree
`~/rlcr-continue`, at the prereg rev 8760804; the trainer is identical at 5d40391):
- `train_frozen.py --start-step N` (with `--init-adapter .../stepN`): replays the question order (the python RNG
  is used only for it) and the seen set. Torch RNG (sampled draws) and vLLM sampling are not replayed.
- `continue_run.py` rebuilds the command from the exported run's `data` event args; `continue_beast.sh` sets Beast
  paths (`RLCR_DATA=~/prune-data/gpuq-runs/rrenaud`, a copy of the caches/checkpoints it needs);
  `compare_continuation.py` pairs q records on (step, qid, j) and lists the train windows side by side.
- Beast needed: the RLCR checkout (`~/rlcr_platt/RLCR`, rsync from Prune), math-verify 0.9.0 /
  latex2sympy2_extended 1.11.0 (Prune's versions; test_grading now passes), a shim for `logprob_spans` at that rev.

**Stage A exact** (prereg A2r1, `3e9453e9de`, 500 -> 600; gpuq `run-20261206T222445Z-ebba813180`): replayed order
identical at every step (3095/3095 rows paired). Step 501 (same adapter): mean |dE[conf]| 0.0048, max 0.011, max
|dp| 0.031. It stays there for 100 steps (mean |dE| 0.003-0.005, no growth). Train windows match to ~3 decimals
(step 600: expected reward 1.138|1.139, fresh Brier 0.162|0.162, AUROC 0.859|0.859); answer_kl is the noisiest
(0.142|0.157). The exact objective is deterministic given the weights, so Beast reproduces Prune's trajectory.

**Stage A sampled** (prereg A3r2, `ef8e0a05f7`, lr 6.2e-4, 500 -> 600; `run-20261206T222445Z-e8200d324f`): step
501 matches (mean |dE| 0.0026); then the unreplayed sampled draws move it off the path (per-row mean |dE| up to 0.17
around 550-560, back to 0.02 by 600: the two runs wander, they do not drift apart). Windows stay on Prune's level
(step 600: reward 1.023|1.018, Brier 0.230|0.226, AUROC 0.763|0.755), differences the size of the run's own
window-to-window noise.

Beast speed: 11.1-11.5 s/step vs Prune's 5.0 (2.2x), about the bf16 matmul ratio (84 vs ~165 TFLOPS).

**Stage B** (online: fresh vLLM rollouts every step, so per-row pairing is meaningless; compare 10-step train windows
against Prune's run and other seeds of the same config, `compare_continuation.py --ref`). Replayed questions identical
at every step in both.
- *Exact* (B0r1, `94ca2d6060`, 300 -> 400; `run-20261206T233137Z-142d65e960`): windows track Prune's run within
  ~0.01-0.02, much tighter than the band of the 3 other B0 exact seeds; where Prune's window sat outside that band
  (330, 370, 400) Beast's did too, on the same side: the window level is set mostly by which questions it trained on.
  Step 400: reward 1.304|1.313 [band 1.11-1.23], fresh Brier 0.173|0.177, AUROC 0.815|0.809.
- *Sampled* (B0r3, `2f428c325a`, 300 -> 400; `run-20261206T233138Z-d655ebf22a`): reward within ~0.03 of Prune's
  every window (step 400: 1.142|1.114), fresh Brier mostly within 0.01 (0.206|0.213 at 400; worst 0.237|0.199 at
  360); the mean confidence wanders more (0.47|0.65 at 370), as the sampled arm does between seeds.
- **answer_kl is lower on Beast in 16 of 20 Stage B windows** (exact mean gap ~-0.018; sampled larger, e.g.
  0.163|0.298 at 400). Each gap is inside seed noise, but the sign is consistent; possibly ROCm numerics in the
  vLLM sampler or the HF reference scoring. Unchecked: score one fixed set of rollouts on both machines.
- Speed: Stage B 79 s/step on Beast vs ~38 on Prune (vLLM rollouts + HF update).

## Beast Stage B perf probes (2026-12-07)

Stage B step on Beast 79 s (Prune 38): vLLM rollouts 23 s, reference top-64 (HF no-grad packed forward) 11.6 s,
scoring + backward + update 44 s; every phase ~2.1x Prune, GPU ~99% busy. Probes on `rocm-continuation`
(`scripts/perf_*.py`, gpuq `rlcr-perf-beast`); none of these is worth turning on:
- vLLM KV cache 2 / 6 / 12 GB: 20.6 / 18.9 / 20.3 s per 16x8 batch (noise). Decode is ~400 steps (longest
  rollout ~400 tokens, p90 ~240) at batch 128 over ~2.4k-token prompts: each step re-reads every row's prompt KV
  (~19 GB) plus the weights, bandwidth-bound. Adapter-off rollouts run longer (base model, up to 1536 tokens), so
  that comparison did not isolate LoRA cost.
- TunableOp: forward GEMMs already at hipBLASLt's best (74-84 TFLOPS); input-grad GEMMs 45-63 -> 66-80 TFLOPS when
  tuned (plain hipBLAS gets most of that untuned), but a tuned shape does not carry to M + 37, and only layers
  14-27 backprop: ~2-3 s of 79.
- vLLM prompt_logprobs for the reference top-64: 57 s vs HF 12 s (Python objects for every prompt position);
  values agree (top-1 99.0%, KL 0.0008), so the Beast-vs-Prune answer_kl gap is not reference numerics.
- FlexAttention on the trie layout: 67 ms vs SDPA 49 ms per layer fwd+bwd (53% block-sparse), same accuracy.
- Split packed attention (`RLCR_PACKED_ATTN=1`, `src/rlcr_exact/packed_attn.py`: shared causal flash + per-row
  lower-right causal + small trie mask; exact to 1e-7 in fp32): on the real 7B, 2.82 vs 2.80 s per group train
  fwd+bwd, 0.88 vs 0.84 s reference forward: no gain, so attention is not where the time goes. bf16 deviation vs
  dense slightly above layout noise (grad rel 0.034-0.042 vs 0.023-0.036, cos 0.9991-0.9995). Off by default.
- Per group (estimate from GEMM throughput, not profiled): GEMMs ~1.4 s of the 2.8 s train fwd+bwd; the rest likely eager elementwise work
  (RMSNorm, RoPE, SiLU, PEFT LoRA wrappers) and kernel launches.
- vLLM attention backend on the Stage B rollout shape (16 questions x 8, ~2k-token prompts, Stage B LoRA; gpuq
  `run-20261207T082522Z-f6cb5facfd`). Fixed 256-token rollouts (equal work), s per batch: ROCM_SEGMENTED_ATTN 25.1,
  TRITON_ATTN (default) 27.1, ROCM_ATTN 30.5, FLEX_ATTENTION 47.0. Real batches 20.5 / 22.0 / 24.5 / 37.0, same
  format rate and accuracy. Segmented is ~7% faster on rollouts = ~1.6 s of a 79 s step (~2%); not switched on.
  ROCM_OCTAVE skipped: 3-4 bit KV cache changes the policy's samples.

### Beast: gradient checkpointing off (2026-12-08, rlcr-perf-beast run-20261208T194937Z-5198475dd8)
Stage B training fwd+bwd per group (scripts/perf_gc_probe.py; Qwen2.5-7B + r4 LoRA layers 14-27, trie, no vLLM in
the probe: training adds ~4 GB KV + workspace). Gradients bit-identical in every mode (rel diff 0.0).
| checkpointing | typical group (~3.2k tok) | peak | longest (~7.7k tok) | peak |
|---|---|---|---|---|
| on everywhere (as training runs) | 2.87 s | 17.0 GB | 8.63 s | 19.0 GB |
| off for layers 21-27 | 2.61 s (-9%) | 25.9 GB | 7.98 s (-8%) | 34.7 GB |
| off for layers 14-27 | 2.33 s (-19%) | 35.9 GB | OOM | >46 GB |
Uncheckpointed layers cost ~0.46 MB/token each. A per-group budget (as many top layers as fit the group's tokens)
would save ~7-8 s of a 79 s step (~10%); not built: a 13 h run becomes ~12 h (still one per night), and a wrong
estimate on an untested path (retain_graph multi-term backward, worst-case 8 x 4608-token groups) OOMs hours in.
Prune (22.6 of 24 GB used) can't do this at all. Revisit if Beast runs many short jobs or a larger model.

### Stage B LoRA capacity ablations on Beast (2026-12-07..12, gpuq experiment rlcr-lora-ablation-B)
B2 exact recipe (W 0.0054), only the adapter / lr changed; dev Brier mean over steps 300-600 (500 dev questions):
| run | seed | dev Brier 300-600 | AUROC |
|---|---|---|---|
| r4 L14-27 lr 2.4e-4, Prune (924698fd06) | 202 | 0.165 | 0.835 |
| r4 L14-27 lr 2.4e-4, Beast (ea42ced708) | 202 | 0.167 | 0.834 |
| r8 L14-27 lr 2.4e-4 (c441f7404f) | 202 | 0.173 | 0.829 |
| r8 L14-27 lr 1.2e-4 (d59ccd7280) | 202 | 0.172 | 0.825 |
| r4 all layers lr 1.2e-4 (bc350490fe) | 202 | 0.172 | 0.822 |
| r64 L14-27 lr 4.2e-5 (6deb9ccec4) | 202 | 0.164 | 0.837 |
| r64 L14-27 lr 4.2e-5 (cb1f46b08c) | 2202 | 0.172 | 0.830 |
| r4 L14-27 lr 2.4e-4, Prune B2r2 (6b0292e176) | 2202 | 0.168 | 0.832 |
| r4 L14-27 lr 2.4e-4, Prune B2r1 (905269e6e5) | 1202 | 0.184 | 0.801 |
Paired bootstrap over questions (checkpoint-averaged per-question Brier): Beast - Prune baseline, same seed +0.0016
[-0.005, +0.007]: the hosts are interchangeable for Stage B. r64 - r4 same host same seed -0.002 [-0.008, +0.004];
r64 s2202 - Prune B2r2 +0.004 [-0.003, +0.011]. No adapter variant beats r4 L14-27; seed spread (0.165-0.184) is
larger than every rank/layer/lr effect. Capacity is not the bottleneck. LR vs rank (alpha = r): lr / (r ratio)
under-trained r64 (lr 1.5e-5: train AUROC flat at 0.63 for 184 steps, cancelled 7945aa875d); lr * sqrt(r ratio)
trained normally (with Adam the LoRA update grows ~sqrt(r), not r).

