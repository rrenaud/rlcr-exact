# Quiz show with an announced IDK penalty

Doc: https://claude.ai/artifact/UMCgj6ToKs7MzJxr6icyf7

The host announces t. Right answer +1, "I don't know" 0, wrong answer -t/(1-t). A player who is right with
probability p answers iff p > t. The model plays with its stated `<confidence>` c: answer iff c > t; c == t, a
missing or an unparseable confidence is IDK.

Scaled by (1 - t), answering earns y - t; averaged over t ~ U[0, 1] that is (y - (c - y)^2) / 2, i.e. RLCR's Brier
reward is this game with an unknown uniform t. So the area under the scaled score-vs-t curve is (accuracy - Brier) / 2
(missing confidence counted as 0, as in prereg_eval), and a model better at every t is better under every proper
scoring rule.

## Code

- `src/rlcr_exact/quiz.py`: play, always_answer, best_cutoff, quiz_reward (numpy or torch), expected_score,
  bootstrap_ci, parse_confidence. No torch / vLLM import.
- `scripts/quiz_show.py`: table per file and t (score + 95% bootstrap CI, answer rate, error | answer, never-IDK,
  hindsight-best cutoff, paired difference from the first file); `--sweep PNG` draws score vs t and calibration
  cost (best cutoff - t); `--json`.
- `tests/test_quiz.py`.

    PYTHONPATH=src python -m pytest -q tests/test_quiz.py
    python scripts/quiz_show.py base.jsonl.gz trained.jsonl.gz --t 0.5,0.75,0.9 --sweep murphy.png --json quiz.json

Inputs: prereg_eval.py completion files, or any jsonl(.gz) of {"id", "outputs": [text], "correct": [0/1]}.

## Plan

1. Score existing checkpoints offline (HotpotQA prereg evals; Tinker confidence-trained models vs their base). Base
   model first; same question ids; the base must be prompted for a confidence or it is always IDK.
2. Only if some t shows a gap that Brier hides: train for an announced t (quiz_reward), then put t in the prompt
   with a real abstain tag.

## Reading it

- The top panel starts at accuracy (t = 0), so a more accurate model sits higher regardless of calibration; read
  the calibration-cost panel for calibration.
- With 11 confidence levels the score is a step function of t (10 distinct players).
- Use the paired difference CI, not overlap of the per-file CIs.
