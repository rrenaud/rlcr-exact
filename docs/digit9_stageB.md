# digit9 ("rlcr9") Stage B, 2026-12-01

Single-digit exact confidence (digit9-stop: digit d -> d/9, tail `</confidence><|endoftext|>` scored) online from RLVR,
at rlcr11's Stage B picks (not retuned): B2 exact s202 lr 2.4e-4 W 0.0054, B0 sampled s200 lr 1e-4 W 0.02. One seed
per arm, same seeds as the rlcr11 runs they pair with. Code de36624. Runs (gpuq digit9-prereg-B): exact
run-20261201T051134Z-f4ce4fc0e4, sampled run-20261201T051134Z-517ab6a63f. rlcr11 pairs: 924698fd06 (B2 s202), c337eaf8f4 (B0 s200).

## Rounding proxy (before the runs, no GPU; scripts/digit9_rounding_proxy.py)
Rounding rlcr11's trained E_q[c] (A2 x3 steps 700-1000, B2 x3 steps 400-600) to d/9 instead of 0.1 costs +0.0000 to
+0.0021 Brier (mean ~0.0007). The grid cannot explain gaps of 0.01+.

## Result (dev 500, greedy; late window = steps 400-600, the pre-registered Stage B amendment window)

| run | Brier | AUROC | RES | REL | iso-CV Brier | acc |
|---|---|---|---|---|---|---|
| digit9 exact | 0.184 | 0.810 | 0.077 | 0.011 | 0.178 | 0.519 |
| rlcr11 exact | 0.167 | 0.834 | 0.089 | 0.007 | 0.166 | 0.538 |
| digit9 sampled | 0.237 | 0.629 | 0.023 | 0.011 | 0.229 | 0.539 |
| rlcr11 sampled | 0.188 | 0.799 | 0.072 | 0.011 | 0.183 | 0.534 |

Paired per question (late-window Brier, 95% bootstrap over questions only, no seed noise):
digit9 - rlcr11: exact +0.017 [+0.009, +0.025], sampled +0.049 [+0.037, +0.061].
exact - sampled: digit9 -0.053 [-0.067, -0.038], rlcr11 -0.021 [-0.030, -0.013].
Stage B seed SD is ~0.009 (exact) / 0.012 (sampled) Brier, so the exact gap is ~1.3 sigma of one-seed noise; sampled ~3.

## Why: same collapse, slower escape
Both formats first collapse onto one near-base-rate level (rlcr11 0.5-0.6 by step 50-100; digit9 5/9 or 6/9 on ~85% of
dev). rlcr11 re-spreads by step 100-200. digit9 exact re-spreads only at ~step 300, and digit9 sampled (lower lr) is
still 47% on 6/9 at step 600 (AUROC jumps 0.65 -> 0.71 over steps 550-600). Stage A showed the same "flat until ~300".
Reads as slower, not capped. The cause is unidentified (format or prompt, not grid); rlcr11's hyperparameters were not
retuned for digit9.

## Verdict
digit9 is behind rlcr11 in all three comparisons so far (A exact +0.018 digit9 / +0.011 digit9-stop, B exact +0.017, B sampled
+0.049); never ahead. As a portable recipe it would need its own lr. The larger exact-vs-sampled gap under digit9 is
confounded by the arms' different lr (sampled 1e-4 escapes the collapse later).

## lr probe (2026-12-03): B2 exact s202 at 2x and 4x lr, W 0.0054

| run | late Brier | AUROC | RES | REL | iso-CV Brier | acc | collapse escape (AUROC > 0.7) |
|---|---|---|---|---|---|---|---|
| rlcr11 exact (2.4e-4) | 0.167 | 0.834 | 0.089 | 0.007 | 0.166 | 0.538 | ~step 100 |
| digit9 1x (2.4e-4) | 0.184 | 0.810 | 0.077 | 0.011 | 0.178 | 0.519 | ~300 |
| digit9 2x (4.8e-4) | 0.211 | 0.718 | 0.052 | 0.013 | 0.203 | 0.519 | ~450 (AUROC exactly 0.50 to step 250) |
| digit9 4x (9.6e-4) | 0.171 | 0.835 | 0.093 | 0.014 | 0.163 | 0.506 | ~100 |

Paired vs rlcr11 exact: 4x +0.005 [-0.007, +0.016] (tie); 2x +0.044 [+0.032, +0.056].
The response to lr is not monotonic (1x 0.184, 2x 0.211, 4x 0.171), so one seed per lr cannot show an lr trend. What
varies is when the run escapes the early single-digit collapse (step ~100, ~300, ~450). Escape timing looks stochastic,
and late Brier mostly tracks it. 4x ties rlcr11 on Brier/AUROC/RES but costs ~3 points of accuracy (0.506 vs 0.538)
and has the highest REL. Read: digit9 can match rlcr11, but its collapse is a sticky state that rlcr11 escapes
reliably (2/2 runs by step ~100-200) and digit9 does not (1/3 runs).

Report page: https://rrenaud.github.io/rlcr-exact/digit9/ (source `docs/digit9_site/index.html`; gh-pages subdir `digit9/`).
Status 2026-12-04: awaiting the call between closing the line and 2 more seeds at 4x lr (~6.5 GPU-h each, low priority).
