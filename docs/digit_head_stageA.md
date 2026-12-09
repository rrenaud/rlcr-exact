# Stage A: exact with trainable digit rows in lm_head (2026-12-06)

**Question.** The LoRA (rank 4, blocks 14-27) leaves `lm_head` frozen, so the rows of `0`..`9` that the confidence is
read through are fixed. Does also training those rows help the exact objective, especially the early escape from
the single-level collapse?

**Change.** `train_frozen.py --digit-head-lr-mult k`: a float32 delta on the 10 digit rows
(`src/rlcr_exact/digit_head.py`), trained with Adam at lr × k in its own param group, saved as `digit_head.pt` next
to each adapter. The rows are shared with answers that contain digits; the answer-KL (full vocabulary, cached
reference) is the only guard. `prereg_eval.py` adds the delta to vLLM's lm_head rows in place for each checkpoint,
so the greedy dev eval sees it (up to bf16 rounding of the patched rows).

**Config.** A2 exact, the best Stage A exact config (lr 1.6e-4, W 0.016, F 0.063, 1000 steps), unchanged; only the head
is new. Paired by seed with the existing rlcr11 A2 runs, so the LoRA init and data order are the same:

| run | head lr mult | pairs with (rlcr11 A2, dev Brier @1000) |
|---|---|---|
| A2 s102 | 0.01 | 0.153 |
| A2r1 s1102 | 0.01 | 0.168 |
| A2 s102 | 0.1 | 0.153 |
| (extra) A2r2 s2102 | 0.01 | 0.172 |

Why a small multiplier: with consistent-sign gradients Adam moves every coordinate by ~lr per step, so a row's logit
moves by up to lr × ||h||_1 per step, which is several logits per step at k = 1 for a 3584-wide post-norm h.
k = 0.01 caps that near a few hundredths per step.

Submit: `scripts/digit_head_submit.sh smoke`, then `main` (~2.3 GPU-h each, 3 runs), `extra` if `main` is borderline.

**Prediction (before any run).**
- k = 0.01: final dev Brier paired gap within ±0.01 (seed spread at @1000 is ~0.015), so most likely "no
  difference". If anything, dev AUROC first passes 0.7 at an earlier checkpoint.
- k = 0.1: faster early movement, more risk: higher REL (overconfident) and digit-answer drift (accuracy down 1-3
  points).
- The digit rows' delta norms (`digit_head_row_norms` in train records) are concentrated on the digits RLCR's levels
  use (`0`, `1` and the decimal digit), not spread evenly.

**Read.** Per checkpoint: dev Brier, AUROC, ECE, accuracy (prereg_eval) against the paired rlcr11 run; the first
checkpoint with AUROC > 0.7; delta norms over training. Accuracy drop > 1 point at k = 0.01 means the shared rows hurt
answers and the confidence-position-only variant is the next step.

## Outcome (closed 2026-12-08): negative

All three main runs tie their paired no-head runs (late-window dev Brier 0.174 vs 0.170, 0.167 vs 0.167, and at
k = 0.1 0.174 vs 0.170; AUROC within 0.007). Against the predictions: "no difference" held; AUROC did not pass 0.7
earlier; k = 0.1 did not lose accuracy or overshoot calibration (it learned an 8.5× larger copy of the same bias);
the delta is a fixed + on 2–4 / − on 7–9 tilt, not concentrated on particular level digits. The `extra` seed was not
run. Write-up and analysis: [failed_experiments/digit_head_stageA](../failed_experiments/digit_head_stageA/).
