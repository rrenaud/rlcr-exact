---
license: mit
pretty_name: Poker Equity with Exact Win Probabilities
task_categories:
- question-answering
- text-classification
language:
- en
tags:
- poker
- calibration
- uncertainty
- reinforcement-learning
- confidence
size_categories:
- 100K<n<1M
configs:
- config_name: g1_high
  data_files: [{split: train, path: g1_high/train.jsonl}]
- config_name: g2_leduc
  data_files: [{split: train, path: g2_leduc/train.jsonl}]
- config_name: g1b_high2
  data_files: [{split: train, path: g1b_high2/train.jsonl}, {split: validation, path: g1b_high2/dev.jsonl}, {split: test, path: g1b_high2/test.jsonl}]
- config_name: g3_three
  data_files: [{split: train, path: g3_three/train.jsonl}, {split: validation, path: g3_three/dev.jsonl}, {split: test, path: g3_three/test.jsonl}]
- config_name: e2_akv88
  data_files: [{split: train, path: e2_akv88/train.jsonl}, {split: validation, path: e2_akv88/dev.jsonl}, {split: test, path: e2_akv88/test.jsonl}]
- config_name: g4_river
  data_files: [{split: train, path: g4_river/train.jsonl}, {split: validation, path: g4_river/dev.jsonl}, {split: test, path: g4_river/test.jsonl}]
- config_name: g5_turn
  data_files: [{split: train, path: g5_turn/train.jsonl}, {split: validation, path: g5_turn/dev.jsonl}, {split: test, path: g5_turn/test.jsonl}]
- config_name: holdem
  data_files: [{split: train, path: holdem/train.jsonl}, {split: validation, path: holdem/dev.jsonl}, {split: test, path: holdem/test.jsonl}]
---

# Poker equity with exact win probabilities

Card-game spots where a model must state **the probability that it wins**, and every spot comes with that probability
computed **exactly**, by enumerating every equally likely way the hidden cards can fall. The goal is to train and
evaluate *confidence*: a calibrated, discriminating probability, scored against the truth instead of against one
noisy outcome.

Each row also carries **one sampled outcome** (a single random deal), which is what an ordinary "was the answer
right?" label would give you. Having both on every row lets you compare training on the exact target with training on
the coin flip.

## Games (configs), easiest first

| config | game | what's hidden | distinct deals | rows (train / dev / test) |
|---|---|---|---|---|
| `g1_high` | one card each, higher rank wins | opponent's card | 52 | 52 (full enumeration) |
| `g2_leduc` | Leduc: J Q K in two suits; pair the board card or have the higher card | opponent's card, board card if not dealt | 36 | 36 (full enumeration) |
| `g1b_high2` | two cards each, compare high card then low card | opponent's two cards | 1,326 | 1,064 / 64 / 198 |
| `g3_three` | three-card poker | opponent's three cards | 22,100 | 17,787 / 1,064 / 3,249 |
| `e2_akv88` | hold'em, A♠K♦ vs 8♥8♣ face up, flop dealt | turn and river (990 runouts) | 17,296 | 13,863 / 835 / 2,598 |
| `g4_river` | hold'em river, both hands face up | nothing: p is 0 or 1 (hand reading) | random | 20,000 / 1,000 / 2,000 |
| `g5_turn` | hold'em turn, both hands face up | the river (44 cards): p = winning rivers / 44 | random | 20,000 / 1,000 / 2,000 |
| `holdem` | hold'em flop/turn/river, opponent face up or unknown | runout and/or opponent's hand (up to ~1M cases) | random | 8,000 / 500 / 1,000 |

The `g1_high` and `g2_leduc` configs are the complete state space, so they have no held-out split; they are meant to be
solved, not generalized to. Every other config is split so that **no deal appears in more than one split**. The three
enumerated games are split by a hash of the deal (80 / 5 / 15). Splits are disjoint by deal, not by equity value: in
`g1b_high2`, for example, 3♣3♦ and 3♥3♠ have the same equity and may land in different splits.

## Fields

| field | meaning |
|---|---|
| `id`, `game`, `split` | |
| `street` | `pre`/`board` (Leduc), `flop`/`turn`/`river` (hold'em games), else null |
| `hero`, `board`, `villain` | cards as strings: rank `23456789TJQKA` + suit `s h d c`, e.g. `"As"`, `"Td"`. `villain` is null when the opponent's cards are unknown |
| `villain_known` | whether the opponent's cards are shown |
| `p_win`, `p_tie`, `p_lose` | exact probabilities over `n_cases` equally likely completions; a tie (split pot) is not a win |
| `n_cases` | how many equally likely completions were enumerated |
| `sampled_outcome` | one random deal's result: `1` win, `0` tie, `-1` loss |
| `sampled_villain`, `sampled_runout` | the cards that deal used, so the outcome can be replayed |
| `prompt` | the question in plain English ("claim" format: always answer "yes"; confidence = P(win outright)) |

## How the numbers were computed and checked

- Hold'em: a vectorized 7-card evaluator over every remaining runout (and every opponent hand when unknown).
  Three-card poker: inclusion–exclusion over the 18,424 opponent hands. The small games: direct enumeration.
- `scripts/poker_release_verify.py` recomputes `p_win`, `p_tie` and `n_cases` with plain nested loops on a random
  sample of every split, and replays **every** row's sampled outcome from its sampled cards. Result: 0 mismatches
  (305 equities, 96,310 outcomes).
- `scripts/poker_eval_crosscheck.py` checks the vectorized hand evaluators against a slow pure-Python reference on
  30,000 random 7-card and 30,000 random 3-card match-ups: 0 disagreements.
- Built by `scripts/poker_release.py` from the generators in `src/rlcr_exact/easy_games.py` and `poker_env.py`; it is
  deterministic given its seed.

## Why both targets

On a spot with win probability `p`, one sampled outcome is a coin flip with variance `p(1−p)`. A model trained to fit
the flip learns `p` only by averaging over many spots with the same `p`, and most spots here have an equity that
appears a handful of times or once (`g3_three` train has 1,490 distinct values in 17,787 rows). With the coin-flip label,
even a perfect model's Brier score is `E[p(1−p)]` (about 0.10 to 0.17 here); against `p_win` it is 0.

The constant-guess baseline against `p_win` is the variance of `p_win`: 0.086 to 0.12 on the configs with uncertainty
(0.25 on `g4_river`, where `p` is 0 or 1).

## Baselines (claim prompt, confidence vs exact p_win)

- Qwen2.5-7B base, RLVR and RLCR checkpoints: no signal on `holdem` (Spearman ≤ 0.12, worse than the constant).
- Inkling-2-Mini (Tinker, native thinking): accurate when it finishes, but it computes exhaustively and often runs
  past a 4,096-token budget.
- Small models trained on `p_win` solve `g1*`, `g2`, `e2`; on `g3_three` an MLP reaches MSE 0.0006 with `p_win` targets
  vs 0.0052 with `sampled_outcome` targets (200k rows).

More: the explainer at https://rrenaud.github.io/rlcr-exact/poker/ and the code at
https://github.com/rrenaud/rlcr-exact (branch `explain-to-expert-poker-player`).
