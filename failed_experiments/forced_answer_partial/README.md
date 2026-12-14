# Forced-answer rows on truncated reasoning, Stage A (closed 2026-12-14, negative)

**Question.** In Stage A (RLVR-hotpot, rlcr11 exact confidence, lr 2.5e-4, F .02, 1600 steps), does adding
teacher-forced rows help confidence? Each row takes a cached rollout's `<think>` cut at a uniform random fraction,
then forces the gold answer (label 1) or a wrong answer from a sibling rollout (label 0), then `<confidence>` (no
analysis). Training sees these on top of the full rollouts.

**Answer: no.** Full-rollout confidence is unchanged or slightly worse. Confidence after partial reasoning gets much
worse: the model learns to tell gold from wrong, but stops ranking its own answers.

| | control s102 | forced s102 | control s1102 | forced s1102 |
|---|---|---|---|---|
| full rollout, dev Brier / AUROC, mean of steps 1000–1600 | .167 / .844 | .169 / .842 | .168 / .847 | .171 / .840 |
| own-answer AUROC at step 1600, 0% / 50% / 100% reasoning | .79 / .80 / .82 | .46 / .51 / .71 | .78 / .80 / .82 | .31 / .31 / .61 |
| gold vs own wrong answer, pair AUROC, 0% / 100% reasoning | .41 / .43 | .61 / .74 | .41 / .44 | .65 / .86 |

- **Why it fails.** Every forced pair is exactly 50% right, so in the no-analysis format the model learns that how
  hard the question is tells it nothing, and its confidence sits near 0.5. That cross-question signal is most of what
  the control's own-answer AUROC comes from.
- **Full rollouts are shielded** because they keep the `<analysis>` before `<confidence>`, which the forced rows
  never have; the model treats the two formats separately.
- **Reasoning length barely matters to the control:** own-answer AUROC is .79 with no reasoning and .82 with all of
  it. Confidence comes mostly from the question and the answer.
- **Weak training signal:** pair AUROC on the forced training rows only reached 0.57–0.60 by step 1600.
- **Not run:** forced rows that keep each question's real base rate (the rollout's own answer after truncated
  reasoning, labelled by its correctness), with gold/wrong pairs at low weight. Given the control's flat dependence on
  reasoning length, a small effect at most is expected.

**Partial-reasoning eval** (`--partial-dev`): the dev cache has one rollout per question, so it uses 200 dev
questions (54.5% correct), each rollout cut at 0 / 50 / 100% of its reasoning, then its own answer (label = its
correctness); for the 91 wrong ones, the gold answer is scored after the same reasoning too. At 100% the reasoning
argued for the wrong answer, so gold there measures recognizing the right answer against its own reasoning.

## Files

- `forced_answer_results.html` — results page (Chart.js and fonts from CDNs): verdict table, full-rollout dev
  curves, partial eval by cut and over training. Also a private artifact:
  https://claude.ai/artifact/38aGCf7ndZ2uVVpDCXEDLi
- `data/forced_answer.json` — per run: dev curves (step, Brier, AUROC, ECE); every partial eval (forced runs every
  200 steps, control checkpoints at 1000 and 1600); forced-row training AUROC and mean confidence (gold / wrong).

Runs (on Prune; exported under `runs/`): control `rlcr11-stageA-bits4best` run-20261209T060540Z-1548a6984a (s102),
run-20261209T060542Z-bcbf7d6d73 (s1102); forced `rlcr11-forced-answer` run-20261214T034953Z-954ae787eb (s102),
run-20261214T034953Z-df26412f7d (s1102); control partial eval run-20261214T034953Z-ec1d14b203.

Code lives on branch `forced-answer` (worktree `~/rlcr-exact/forced-answer`, not merged, @65c87d0):
`src/rlcr_exact/forced.py`, `train_frozen.py --forced-rows / --partial-dev / --partial-every`,
`scripts/stageA_run.sh` (PARTIAL=), `scripts/partial_eval_ckpts.sh`.
