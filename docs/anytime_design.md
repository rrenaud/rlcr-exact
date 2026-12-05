# Anytime accuracy: a per-question answer trie, early-accuracy reward and terser traces

Status: design and read-only tooling, 2026-12-05. Nothing trained or run yet. The TODO is in NOTES.md
("Next experiment: anytime accuracy").

## Motivation

- Final-answer correctness gives one bit per rollout and says nothing about where in the reasoning the answer was
  settled. Two rollouts that are both right, one after 40 tokens and one after 400, get the same reward.
- The exact-confidence work reads the model's distribution over 11 confidence strings exactly instead of sampling
  one. The same move works for answers. HotpotQA answers are short, and a question's GRPO group gives only a few
  distinct answers, so the per-question answer set is small enough to put in a trie.
- Last round's test-time-scaling result (NOTES, 2026-10-26): the confidence heads learned difficulty, not which of a
  question's answers is right. Within-question AUROC was 0.54–0.57. A signal tied to the gold answer at each cut is
  a within-question contrast by construction.

## Definitions

For rollout i of a question, with thinking of length L_i completion tokens, and budgets b in B (completion tokens):

- **Cut points:** t_b = min(b, L_i), plus the end of thinking t_end = L_i. A budget past the end cuts at the end,
  because the model already stopped and its answer there is its final one.
- **Forced branch:** prompt + completion[:t] + S + candidate, where S is the question's most common
  `</think>…<answer>` text (usually `"</think>\n<answer>"`).
- **Candidates:** the gold answer (as is, and with the rollouts' usual leading whitespace) and every distinct answer
  the question's rollouts gave, each followed by `</answer>`. Mass off the trie counts as wrong.
- **Readouts at each cut t:** q_t(a), the exact probability of each candidate, and from it
  - acc_t = Σ_{a ≡ gold} q_t(a), using RLCR's exact match after normalize_answer, with the F1 ≥ 0.5 tier alongside;
  - top_em_t, whether the argmax candidate is correct;
  - own_t, the probability of the rollout's own final answer (how settled the trace is);
  - mass_t, the trie's total mass (coverage).

**Anytime reward.** For weights w over the cuts (summing to 1), R_any = Σ_t w_t acc_t. This is expected accuracy
when thinking is stopped at a random budget T ~ w. With w = one-hot on the end cut it reduces to RLCR's correctness
term (as a probability instead of a sampled grade). Shifting weight earlier charges for tokens that don't raise
accuracy, which pushes toward terse traces. Unlike a token-count penalty, it leaves hard questions free to keep
reasoning that pays off.

**Credit assignment.** acc_t depends only on tokens before t, so token i's return is
G_i = Σ_{t : i < t} w_t acc_t. With a per-budget group baseline (acc_t minus the group mean at that budget), this
gives a dense per-token advantage. Cutting at fixed budgets, not at sentence boundaries, keeps the cuts aligned
across a group.

**Gradient structure (for training, not built).** Same split as Stage B:
- reasoning tokens get REINFORCE with G_i;
- the forced-answer branch has an analytic gradient through q_t.

The branch's gradient should be stopped or kept small. The goal is better traces, not a model that is better at
answering after an injected tag it never sees at test time.

**Why this isn't the "predictability" hazard.** A per-cut Brier reward pays for any prefix whose outcome is easy to
predict, so it rewards committing early whatever the commitment. acc_t pays only for being right early. A wrong
early commitment is charged at every later cut too.

## What is built

- `src/rlcr_exact/trie_score.py::branched_candidate_logps(model, prefixes, cuts, suffix, trie)`: every cut of every
  row in one forward. Each row runs once, and their common start (the prompt) runs once for all rows. Each branch
  hangs a copy of suffix + trie off its cut, with RoPE positions continuing from the cut. It is differentiable, and
  tests check that it equals scoring each truncated sequence separately, in values and in LoRA gradients
  (`tests/test_anytime.py`).
- `src/rlcr_exact/anytime.py`:
  - `answer_candidates` (trie and EM/F1 labels);
  - `think_end` (token offset of `</think>`);
  - `forced_suffix`;
  - `budget_cuts`;
  - `budget_weights` (end weight plus uniform over budgets);
  - `anytime_reward`;
  - `token_returns`.
- `scripts/anytime_curve.py`: the read-only curve over a rollout file, for the base model and any adapters. It
  writes `anytime.jsonl` (per rollout, per model, per cut) and `summary.json`.
  - Run on Modal: `modal run modal_app.py::anytime_curve --rollouts rollouts_k8.jsonl [--runs RUN,...] [--extra "--limit 200"]`.
  - Smoke-tested only on a tiny random model on CPU.

## Experiment plan

### AT0: read-only curves (no training)

**Data.** `/tts/rollouts_k8.jsonl`: 8 samples per dev and test question at T 0.7 from RLVR-hotpot. Also the released
RLCR-hotpot (`mehuldamani/hotpot-v2-brier-7b-no-split`) on its own rollouts, if generated.

**Budgets.** 0, 16, 32, 64, 128, 256, 512, end.

**Report:**
1. Mean acc_t, top_em_t and own_t against budget, and mean thinking length.
2. **Plateau budget:** the smallest b with top_em ≥ 95% of the end value.
3. **Check on the forced suffix:** the end cut's top_em should agree with the file's `correct` for at least 90% of
   rollouts. If it doesn't, the forced branch is off-distribution and later cuts can't be trusted.
4. mass_t: how much probability goes to answers outside the group.
5. **Within-question discrimination of early acc_t:** among a question's rollouts that end right vs. wrong, does
   acc at 64 or 128 tokens already separate them? Compare with the trained confidence heads' 0.54–0.57.
6. Split by question type: yes/no questions (about 20% of HotpotQA) sit near 0.5 at every cut for free.

**Go/no-go.**
- Plateau well before the median thinking length (say ≤ 50% of it): there is terseness to gain → AT1.
- acc_t flat until the end: reasoning is doing work, and the anytime reward would mostly buy little → AT1 at low
  early weight only.
- End-cut check < 90%: fix the forced branch first (try other suffixes; score the end cut without forcing).

### AT1: online training with the anytime reward (Stage B code)

**Arms:**
- (a) RLCR reward (end weight 1, the existing baseline);
- (b) end weight 0.5;
- (c) end weight 0.2.

All arms keep the format and confidence terms. Per-budget group baseline and per-token returns come from
`token_returns`. Branch gradient stopped.

**Evaluate on dev:**
- the accuracy-versus-mean-completion-tokens Pareto curve against arm (a), at the same steps;
- calibration (Brier, AUROC);
- AT0's curves again, to see whether the plateau moves earlier;
- a faithfulness probe: the share of rollouts where own_t is near 1 at the first cut but thinking runs long
  (decorative reasoning).

**Win.** Matching (a)'s accuracy within noise with clearly fewer tokens, or more accuracy at matched tokens.

### AT2: the confidence at each cut, and a learned stop

Add the confidence trie after the forced answer at each cut, with target acc_t (exact):
R_t = acc_t + λ (1 − (c_t − acc_t)²).

At decode time, stop thinking at the first budget where c_t clears a threshold (a learned version of DEER's
confidence-gated early exit). Compare against fixed budgets on accuracy versus tokens.

## Risks and gotchas

- **The forced tag is off-distribution at mid-sentence cuts.** AT0's end-cut check bounds how wrong it is at the
  end, not early on. Option: cut only at sentence boundaries and snap budgets to the nearest one.
- **Tokenisation seam.** Candidates are tokenised on their own, after a separately tokenised suffix, so a merge
  across `<answer>`/answer may differ from free generation. The end-cut check covers this as well.
- **Paraphrases off the trie** count as wrong. Gold is added in the rollouts' own whitespace style, and F1 ≥ 0.5 is
  reported as the lenient tier.
- **Gold in the trie is not leakage:** it only scores; generation never conditions on it.
- **Cost.** Branches add (suffix + trie nodes) × cuts × rollouts tokens to the packed sequence. With 8 rollouts,
  8 cuts and a trie of about 60 nodes, that is about 4k tokens per question beyond the rollouts. The script chunks
  rollouts to `--tokens-per-forward`. The attention mask is dense, as in `packed_candidate_logps`.
- **bf16.** The branched layout matches separate scoring in exact arithmetic. In bf16 the values will differ slightly,
  as with the tries-last layout (NOTES, rlcr11 section).
