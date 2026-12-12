# rlcr11 exact on Tinker (Inkling-2-Mini, free tier)

Goal: the most efficient implementation of rlcr11 exact (the Stage B/C online recipe of `scripts/train_frozen.py`)
on Tinker's free tier (rate limited, no token bill), with RLCR's k = 1 as the paired arm. Code: `tk/`.
Env: `/home/rrenaud/envs/tinker` (tinker 0.40.0, tinker-cookbook 0.7.1, tml-renderers 0.5.0); key `~/.tinker_api_key`.

## Design: one cross-entropy datum per rollout

Training is on-policy (one Adam step per batch, rollouts from the weights being trained), and Tinker's trainer
logprobs equal its sampler's bit for bit (checked: first-token, digit and tail logprobs, base vs fresh-LoRA sampler vs
trainer forward, all max |diff| 0). So q(c|a) is computed on the sampler before the update, and every gradient term is
linear in the logprobs with known coefficients: each step is one built-in `cross_entropy` forward_backward with a
weight matrix (`tk/objective.py`). No custom loss, no client round trip.

- Exact arm, per well-formed rollout: 11 sampler requests score prefix + candidate with `prompt_logprobs_last_n`
  (prefix-cached, ~9 tokens each) -> log q of the 11 candidates, r(a) = sum q R. Datum = prompt + completion through
  `<confidence>` + one candidate path. The first confidence token (0 / 1) and, on the 0-branch, the digit are 2D
  targets with exact weights (Rao-Blackwellised head); the rest of the other candidates (the `.`, the `0` of 1.0,
  each value's tail `</confidence><|end_message|><end>`) are estimated by sampling the path branch ~ S_b / r and digit
  ~ qR / S_0 with matching weights: unbiased (`objective.test_unbiased`, by enumeration). Answer tokens: weight
  A = r - group mean (malformed rollouts earn 0 and train every token at -mean).
- Sampled arm: the rollout's own completion, every token at its advantage; its confidence earns R(v) only if it spells
  one of the 11 candidates token for token, else 0 (the rlcr11 rule, both arms).
- Both arms: the same datum lengths (prefix + ~9 tokens), the same loss call, so compute is comparable; the exact arm's
  only extra cost is the q-scoring requests (~10 s / step at 16 x 8).
- Answer KL: W * k3 per answer token against the untrained model (the fresh LoRA's sampler equals the base exactly).

## Inkling-2-Mini facts (step-0 probes, 2026-11-25; `tk/probe_sample.py`, `tk/probe_score.py`)

- 26B-A5B MoE, h200k tokenizer. Digits are single tokens; two-decimal values merge (`0` `.` `95`), so leakage off the
  list sits at the digit position, which the exact head covers. Model spelling: `<confidence>0.85</confidence>`
  (unspaced), then `<|end_message|><|content_model_end_sampling|>`.
- It always thinks natively first (effort 0.0 too). Prefilling the text channel to skip it gave format 0.32 strict /
  0.69 relaxed but accuracy 0.16; native thinking: relaxed format 0.64, accuracy 0.30, ~980 tokens, 30% truncated at
  1536. Chosen: native thinking at effort 0.0, format `[<think>..</think>] <answer> <analysis> <confidence>` (the native
  thinking stands in for RLCR's `<think>`).
- Of well-formed confidences only ~18% are on the rlcr11 list (0.95, 0.98, 0.82 ... dominate). Listed mass q: 0.001-0.93,
  mean 0.42; tail mass after a digit >= 0.99 except rare values (0.0: 0.92). So the head carries the signal.
- Full-size step (16 x 8): ~67 s steady (gen 44, scoring 10, train 13; first step ~150 s), ~370k train tokens;
  600 steps ~ 11 h per arm.

- Free tier: at most 2 concurrent training clients; a third is paused ("concurrent training clients rate limit
  hit") and blocks silently. Run at most two jobs (incl. diagnostics, which need a training client to get sampler weights).
- Answer KL is real, not a measurement artifact: for a trained adapter, decode, prefill and trainer logprobs agree bit
  for bit, and LoRA-vs-base k3 is ~0.008 nats/token after 2 steps, concentrated in a few tokens (up to 1.3 nats). It is
  ~7-8 nats per row from step 2 at lr 1.5e-5 and 6e-5 alike (likely MoE routing flips), so train KL is a poor drift
  gauge here; dev accuracy / format are the guard.
- Storage: each save_state is 0.544 GB at $0.10/GB-month (not free).

## Deviations from the local recipe (knobs)

Model and start (Inkling-2-Mini untrained, not RLVR-hotpot / released RLCR: results are not comparable to the prereg
numbers); native thinking + relaxed format; LoRA rank 4 on all layers (attn + MLP, no unembed) instead of layers 14-27;
k3 KL on sampled tokens instead of top-64 coarse KL (its gradient is that of KL(ref || policy), the reverse direction);
head exact + tails sampled (unbiased) instead of fully summed; rollouts at T = 1.0 (exactly on-policy) where the local
Stage B/C runs generated at T = 0.7 and trained untempered logprobs (gen_temperature 0.7, policy_temperature null in
their logs, although docs/prereg_*.md say 1.0); advantages divided by the step's well-formed rows, not all rollouts.
Kept: RLCR reward (0.5 format + 0.5 correct + 0.5 Brier), rlcr11 levels, group-mean advantage without std, 16 x 8 per
step, 600 steps, Adam (beta2 0.999, eps 1e-8), the 4k fresh-train questions, dev = first 500 fresh-dev.

## Plan

1. lr probe (exact arm, 100 steps each): C0's lr 2.4e-4 drifts fast here (k3 KL ~12 nats per row after one step,
   listed mass 0.18 -> 0.76 in two small steps), so try 2.4e-4, 6e-5, 1.5e-5 at W 0.0054. Read dev format / accuracy /
   Brier / AUROC at steps 50 and 100 plus train KL and listed mass. Pick the lr that improves dev Brier without
   losing accuracy.
   Result (dev 200, step 0 -> 50 -> 100): 6e-5 Brier 0.258 -> 0.191 -> 0.198, AUROC 0.679 -> 0.817 -> 0.789, acc
   0.435 -> 0.495 -> 0.500, KL ~24 nats/row; 2.4e-4 Brier -> 0.190 -> 0.189, AUROC -> 0.819 -> 0.803, acc -> 0.500 ->
   0.505, format 0.99, KL ~51. Within noise of each other; chose 2.4e-4 (recipe default, nominally best). 1.5e-5 barely
   moved in 17 steps. Note: greedy dev eval is not bit-deterministic (step-0 format 0.648 vs 0.656 across two runs).
2. Paired arms at that lr, 600 steps, exact and sampled interleaved per seed; then replicates.
   Launched 2026-11-25 3:00 PM PT: `data_tinker/pair/{exact,sampled}_s300` (lr 2.4e-4, seed 300, dev 500).
   s300 result (dev 500, mean over the 9 evals at steps 200-600): Brier exact 0.170 / sampled 0.169, AUROC 0.826 /
   0.821, accuracy 0.546 / 0.564. Tie on calibration; exact is noisier between checkpoints (step 450 dip: acc 0.484,
   mean conf 0.43). Best dev checkpoints: exact 550 (Brier 0.152, AUROC 0.854), sampled 500 (0.160, 0.820). Final step
   KL 87 / 77 nats per row. Wall clock: sampled 10.3 h, exact 13.4 h. Replicate s301 launched 2026-11-26 4:30 AM PT.
   s301 (same summary): Brier exact 0.168 / sampled 0.173, AUROC 0.828 / 0.815, accuracy 0.556 / 0.556; final KL
   69 / 49. Two seeds: exact AUROC ahead in both (+0.005, +0.013), Brier -0.001 / -0.005; within checkpoint noise.
   s302 (same summary): Brier exact 0.162 / sampled 0.176, AUROC 0.842 / 0.812, accuracy 0.542 / 0.557.
   Three seeds: exact AUROC ahead in all three (+0.005, +0.013, +0.030), Brier -0.001 / -0.005 / -0.014 (s300 a tie),
   accuracy sampled +0.018 / 0 / +0.015. Per-question dev dumps of the step-600 checkpoints (tk/dump_dev.py,
   tk/conf_dist.py): the exact arm's stated values are calibrated as is (isotonic recalibration gains 0.001 in s300 and
   s301), the sampled arm's are not (0.024 in s300, 0.003 in s301); s302 dumps pending (Tinker slots lent to the poker pair).
