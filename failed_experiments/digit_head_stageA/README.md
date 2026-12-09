# Digit head, Stage A (closed 2026-12-08, negative)

**Question.** Does giving the confidence readout its own trainable weights (a float32 delta on the ten lm_head rows
of the digit tokens `0`–`9`, own Adam group at lr × k) improve rlcr11 exact training on top of the rank-4 LoRA?
Plan and pre-run prediction: [docs/digit_head_stageA.md](../../docs/digit_head_stageA.md).

**Answer: no.** Dev, 500 questions, late window = mean of checkpoints 600–1000:

| run | late Brier | late AUROC | paired no-head (late Brier / AUROC) |
|---|---|---|---|
| s102, k = 0.01 (`…0b99fc9254`) | 0.1741 | 0.831 | 0.1699 / 0.837 (`rlcr-prereg-A …9d2314faca`) |
| s1102, k = 0.01 (`…67d9c4c73d`) | 0.1669 | 0.832 | 0.1666 / 0.832 (`rlcr-prereg-A …3e9453e9de`) |
| s102, k = 0.1 (`…864ea1444f`) | 0.1737 | 0.833 | 0.1699 / 0.837 (`…9d2314faca`) |

**Why** (details in the explainer):
- The frozen centered digit rows are well conditioned (rank 9, condition number 1.8), so the LoRA can already move
  `h` to produce any digit preference. The head reads the same `h`, so it adds no information.
- The head learns one reproducible, mostly rank-1 tilt (+ on 2–4, − on 7–9; cos 0.87 across seeds, 0.89 across
  k), almost all in its first ~50 steps; afterwards its increments are uncorrelated. Adam uses ~2% of its budget,
  so it is not lr-limited: k = 0.1 gives an 8.5× larger copy of the same delta.
- At the decimal slot (200 dev rows) its logit change is 42× smaller than the LoRA's and 98% row-constant. Ablating
  it at step 1000 leaves Brier 0.1827 and AUROC 0.818 → 0.819.
- A linear probe on `h` shows the LoRA already closed the readout gap: after training, the model's own AUROC (0.82)
  beats the probe (0.77).

## Files

- `digit_head_circuit.html` — the explainer page (self-contained). Also published as a private artifact:
  https://claude.ai/artifact/FVYdajHqsAasSJW6m1472V
- `data/` — `anatomy.json` (activation decomposition + ablation, from `scripts/digit_head_anatomy.py`), `probe.json`,
  `weights.json` / `rank.json` (delta anatomy per checkpoint), `logs.json` (fresh-rollout training curves),
  `bundle.json` (what the page embeds).
- `*.py` — the analysis scripts (CPU; read checkpoints from `/data/gpuq-runs/rrenaud/…` on the GPU box; run from the
  repo root with `CUDA_VISIBLE_DEVICES=`). They were written to read/write `scratch_dh/`; point them at `data/`
  to rerun. `build.sh` concatenates `page_*` + `data/bundle.json` into the page.
- Run exports: `runs/rlcr-digit-head-A/`. Training code: `--digit-head-lr-mult` in `scripts/train_frozen.py`.
