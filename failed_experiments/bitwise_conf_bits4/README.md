# bitwise confidence (bits4), Stages A and B (closed 2026-12-08, negative)

**Question.** Does writing confidence as 4 binary digits (`<confidence_bits>bbbb`, a depth-4 tree with 16 levels
graded n/15, scored exactly over the tree) give better confidence than decimal rlcr11? A side test, pause8 (8 forced
`.` tokens before the decimal value), checked the "more compute per output" idea.

**Answer: no.** bits4 works but only ties rlcr11, and it costs more to get there.

| | bits4 | rlcr11 |
|---|---|---|
| Stage A, A2 settings, AUROC @1000 (s102 / s1102) | .820 / .820 | .839 / .833 |
| Stage A, tuned (g3: lr 2.5e-4, F .02 / g1), late AUROC | ~.845 | .841 (A2 lr); .844–.847 at lr 2.5e-4, F .02 |
| Stage B, B2 settings, dev Brier / AUROC @400 | .182 / .792 (F .02) | .174 / .826 (s202), .178 / .810 (s1202) |

- **pause8 = rlcr11** on both seeds (AUROC ~.836): compute before the decision via inert tokens does nothing.
- **bits4 plateaus.** In Stage A it sits at AUROC ~.61 for ~550 steps at A2 settings (400–500 at lr 2.5e-4) before
  escaping. In Stage B it escapes between steps 350 and 400.
- **Stage B needs a support floor.** At the prereg default (F = 0) q collapsed to a single level by step 30 and never
  recovered (830 steps, ~8.5 GPU-h, no dev eval). F = 0.02 (a deviation knob) prevents it.
- **Why it can't win:** consistent with rlcr21 (0.05 grid, no gain; explainer https://rrenaud.github.io/rlcr-exact/brier/): Brier is limited by
  discrimination, and the format doesn't change what the model knows about its answer.
- **Matched control (run 2026-12-09, experiment `rlcr11-stageA-bits4best`, runs 1548a6984a s102 / bcbf7d6d73 s1102):**
  rlcr11 at bits4's best settings (lr 2.5e-4, F .02, 1600 steps) gains too, so bits4's small Stage A edge was tuning.
  Dev mean over steps 500–1000 vs rlcr11 A2 (Brier/AUROC): s102 .181/.829 vs .186/.825, s1102 .176/.830 vs .185/.825.
  Late mean 1000–1600: .167/.844 (s102), .168/.847 (s1102), vs bits4 g3 .169/.842. Answer KL unchanged (~.76–.90 at
  800–1000). Small, same direction on both seeds; part of the late gain is the extra 600 steps (no rlcr11 A2 1600-step
  run without warm-ce exists; g7 with warm-ce .1 reaches .174/.839).

## Files

- `bits4_results.html` — results page (self-contained apart from Chart.js and fonts from CDNs): verdict, Stage A
  sweep table and curves, Stage B curves. Also a private artifact: https://claude.ai/artifact/4mdUcQFSqfTcghGPe1D1XA
- `bitwise_conf_notes.md` — full running notes (format probes, Stage A, sweep, Stage B), copied from
  `docs/bitwise_conf.md` on branch `bitwise-conf` @1e188ab.
- `data/stageA_sweep.json` — Stage A teacher-forced dev curves per run (what the page embeds) + prereg lr points.
- `data/stageB.json` — Stage B greedy dev metrics per checkpoint (bits4 F .02, rlcr11 B2 s202/s1202) and the F = 0
  run's training curve showing the collapse.

Code lives on branch `bitwise-conf` (worktree `~/rlcr-exact/bitwise-conf`, not merged): `--scorer bits4` /
`bits.py`, `online.bits_as_rlcr`, `prereg_eval.py --bits4`, `scripts/stageA_run.sh`, `scripts/stageB_run.sh` (F=,
CONTINUE=). gpuq experiments: `bitwise-conf-stageA`, `bitwise-conf-sweep`, `bitwise-conf-stageB`.
