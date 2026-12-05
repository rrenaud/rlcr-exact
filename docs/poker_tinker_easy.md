# Tinker: exact vs sampled confidence RL on the easy-game mix (2026-11-27)

**Setup.** Inkling-2-Mini (free tier) trained with rlcr11-tinker's `tk/train.py`, unchanged: lr 2.4e-4, W 0.0054,
16 questions x 8 rollouts, 1,536 max tokens, rlcr11 grid, RLCR reward (format + correct + Brier). 200 steps per arm,
seed 400. Data: `data/tinker_easy`, 8,000 train rows (g1b two-card high, g2 Leduc, g3 three-card, g5 face-up turn,
2,000 each) and 200 dev. Claim format: the answer is always "yes" and the confidence is P(win). The gold label is one
sampled outcome per row. Launcher `scripts/tk_easy_pair.sh`. Sampled ran 5:23-9:10 AM PT, exact 6:18-10:57.

**Inkling before training.** It solves these games when it finishes thinking (4k cap: Spearman 0.94-0.99). At the
1,536-token training budget only 5% of completions finish, but those are near perfect (Spearman 0.89).

## Trainer's dev eval (greedy, 200 dev, against the sampled label)

| step | sampled: format / mean conf / Brier | exact: format / mean conf / Brier |
|---|---|---|
| 0 | 0.04 / 1.00 / – | 0.04 / 1.00 / – |
| 50 | 0.97 / 0.97 / 0.458 | 0.83 / 0.82 / 0.383 |
| 100 | 0.74 / 0.59 / 0.236 | 0.97 / **0.99** / 0.470 |
| 150 | 0.93 / 0.65 / **0.220** (AUROC 0.645) | 0.89 / 0.85 / 0.342 |
| 200 | 0.73 / 0.52 / 0.237 | 0.91 / 0.59 / 0.253 |

- **Exact collapsed to confidence 1.0 for about 100 steps,** then escaped. Early on, the only completions that
  finished in budget were confident; once q sits on 1.0, the exact gradient for the other levels vanishes. There
  is no support floor in tk/train.py, and Stage B runs elsewhere show the same failure.
- **Per-row KL to the base model was 130-200 nats,** a large rewrite of its reasoning to fit the budget.

## Against the exact oracle (scripts/tk_poker_eval.py --state, same 200 dev spots)

| checkpoint | decoding | parsed | Spearman vs p_win | Brier vs oracle | constant |
|---|---|---|---|---|---|
| base | T 0.7, k 4 | 0.05 | 0.89 | 0.019 | 0.20 |
| sampled step 150 | T 0.7, k 4 | 0.99 | -0.03 | 0.304 | 0.246 |
| sampled step 150 | greedy | 0.93 | -0.13 | 0.309 | |
| sampled step 200 | T 0.7, k 4 | 0.82 | 0.16 | 0.248 | 0.246 |
| exact step 150 | T 0.7, k 4 | 0.98 | -0.02 | 0.414 | 0.246 |
| exact step 200 | T 0.7, k 4 | 0.98 | -0.05 | 0.286 | 0.246 |
| exact step 200 | greedy | 0.91 | 0.11 | 0.270 | |

- **RL destroyed the equity skill in both arms.** They learned to finish inside the budget by dropping the
  computation, and their stated equity is uncorrelated with the truth (|Spearman| <= 0.16) and no better than a
  constant. Confidence never goes below 0.4, even on spots that are certain losses.
- **The trainer's dev metric misled.** Sampled step 150 looked best against the noisy labels (Brier 0.220,
  AUROC 0.645). The greedy oracle eval of the same checkpoint does not reproduce that (Brier vs label 0.295, AUROC
  0.435). With 200 spots and one coin-flip label each, label-based dev metrics cannot rank these runs.
- **No exact-vs-sampled conclusion is possible here.** Both arms end at chance; exact also suffered the collapse.

## Why, and what would fix it

The reward pays for format and for Brier against one coin flip per question. Computing equity is expensive at
1,536 tokens, and its payoff through one noisy label is tiny, so the cheapest policy is to stop computing and hedge.
This is the toy's lesson (notebooks/poker_akv88.py) at LLM scale: sampled labels cannot teach a function when every
state gets about one label.

Next:
- **Oracle reward:** Brier against p_win instead of the coin flip, i.e. exact over the outcome. This removes the
  label noise.
- **A larger budget:** 4,096 tokens, where base Inkling already finishes 38-98% of spots, so RL refines rather
  than rewrites.
- **A support floor for the exact arm,** so a confident start does not absorb it.

# Follow-up: oracle Brier + 4,096-token budget, sampled arm only (2026-12-04)

**Changes.** `tk/train.py --oracle` (rlcr11-tinker 3be5b2d): the correctness/Brier target is the exact P(stated answer is
right), `p_win` for "yes", `1 - p_win` for "no", 0 otherwise, instead of one sampled outcome. `--max-tokens 4096`.
Everything else as above (seed 400, 200 steps). Launcher: `ORACLE=1 MAXTOK=4096 TAG=_oracle4k scripts/tk_easy_pair.sh
sampled`. Ran 10:35 AM - 4:00 PM PT. Final state `tinker://f2bac22f-5fc5-5c16-abf7-5850fa89f612:train:0/weights/step0200`.

Trainer's dev eval (greedy, 200 dev spots; oracle columns score the parsed rows against the true P(stated answer right)):

| step | parsed | mean tokens | mean conf | Brier vs oracle | constant on same rows | Spearman vs oracle |
|---|---|---|---|---|---|---|
| 0 | 0.22 | 3,785 | 0.43 | 0.336 | 0.093 | -0.12 |
| 50 | 0.78 | 2,609 | 0.80 | 0.053 | 0.060 | 0.62 |
| 100 | 0.79 | 2,688 | 0.84 | 0.037 | 0.041 | 0.58 |
| 150 | 0.73 | 2,742 | 0.82 | 0.041 | 0.047 | 0.62 |
| 200 | 0.73 | 2,732 | 0.79 | **0.029** | 0.041 | **0.66** |

- **The fixes kept the equity skill.** Stated confidence tracks the true probability (Spearman 0.66 at step 200,
  vs about 0 for both 1,536-token label-trained arms), and Brier ends 31% below the constant. Length settled at
  about 2,700 tokens instead of collapsing.
- **The model stopped following "Answer yes".** From about step 28 it answers "no" on likely losses, since the oracle
  reward scores "no" against 1 - p_win. Training-batch expected accuracy reached 0.62-0.71, against 0.47 for always-yes
  and 0.78 for always picking the favourite. So the task became "call the winner, then give confidence"; it still
  needs the equity computation. To keep strict P(win), score off-instruction answers 0.
- **Caveats.** 27% of dev spots still truncate under greedy decoding; the oracle metrics cover parsed rows only. One
  seed, sampled arm only; no exact arm run with this reward yet.

# Time-matched exact arm (2026-12-04)

**Setup.** Exact arm, same reward (`--oracle`), budget (4,096) and seed (400) as the sampled run above, rlcr11 grid.
`--fast-q` (rlcr11-tinker 3f5e445): q from one sparse target-logprob request per rollout (first token over {0, 1},
`.`, the ten digits after `0.`; tail taken as 1) instead of 11 full candidate requests; matches the 11-request scorer
to 2e-4 in probability; scoring costs 3-13 s of a ~100 s step. **Time-matched:** stop at the sampled run's 18,879 s of
train-step time (evals excluded) and eval at its eval times (4,311 / 8,419 / 13,040 / 18,879 s). Exact reached step
181 (sampled 200). Ran 4:05-9:25 PM PT; final state `tinker://29bdaa60-5c86-5c52-8d99-b9929d1a3fae:train:0/weights/step0181`.
Different Tinker load per run (70-200 s/step in both) is not controlled.

**Why rlcr11, not single-digit (rlcr9).** The grid is not the bottleneck: a perfect forecaster rounded to 0.1 loses
0.0006 Brier vs the oracle, rounded to d/9 0.0009, against the trained model's 0.03. On Tinker the one-digit format
saves nothing either (rlcr11's q is one request with --fast-q), and digit9 trailed rlcr11 in every HotpotQA comparison.
For reference, a perfect forecaster's Brier against the sampled outcome is E[p(1-p)] = 0.140 on dev.

## Trainer's evals at matched times (greedy, 200 dev; scores only parsed rows, so rows differ between arms)

| train secs | exact step: parsed / Brier vs oracle / const / Spearman | sampled step: parsed / Brier / const / Spearman |
|---|---|---|
| 4,311 | 42: 0.49 / 0.037 / 0.038 / 0.63 | 50: 0.78 / 0.053 / 0.060 / 0.62 |
| 8,419 | 76: 0.75 / 0.067 / 0.063 / 0.35 | 100: 0.79 / 0.037 / 0.041 / 0.58 |
| 13,040 | 130: 0.70 / 0.034 / 0.042 / 0.44 | 150: 0.73 / 0.041 / 0.047 / 0.62 |
| 18,879 | 181: 0.54 / 0.016 / 0.035 / 0.74 | 200: 0.73 / 0.029 / 0.041 / 0.66 |

Greedy decoding truncates a lot (exact 47% at the end), so these compare different subsets.

## Final checkpoints on the same spots (scripts/tm_compare.py; tk_poker_eval, 200 dev x k 4, T 1.0, 4,096 tokens)

| | exact s181 | sampled s200 |
|---|---|---|
| finished | 0.92 | 0.97 |
| mean tokens | 2,890 | 2,510 |
| answers "no" | 0.60 | 0.67 |
| mean P(stated answer right) (ceiling 0.79) | **0.742** | 0.716 |
| picks the favourite | **0.89** | 0.85 |
| Spearman implied P(win) vs p_win | **0.72** | 0.69 |
| Brier vs oracle (own finished completions) | 0.049 | 0.059 |
| constant on the same completions | 0.052 | 0.063 |

Paired over spots (per-spot mean squared error, bootstrap 95% CI over spots):
- spots both arms finished (200): exact - sampled = **-0.011 [-0.021, -0.002]**
- full coverage (unfinished = "yes" at 0.5): -0.008 [-0.017, +0.001]

**Reading.** At equal training time, exact ends ahead: it picks the favourite more often and its Brier is 0.011
lower on the same spots, with the CI just excluding 0; it stays ahead but not significantly when unfinished
completions count against it. Most of the gain is in the yes/no choice, not the stated confidence: within each arm the
confidence only beats the constant by about 6% at T 1.0. Exact also learned length later (dev truncation 51% at
4,311 s vs 22%) and dipped at 8,419 s (Spearman 0.35) before recovering. One seed per arm, so seed noise is not in the
CI.
