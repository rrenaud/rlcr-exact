# Bitwise exact confidence: starting notes (2026-12-01)

## Idea

Have the model write its confidence as a binary fraction (`0.1011` = 11/16) and score it
exactly over the whole bit tree, instead of over the decimal grid (rlcr11/rlcr21) or a
single decimal digit (trie-minimization). Each bit halves the interval: bit k picks the
left or right half at depth k.

## Qwen2.5 tokenization (checked on 7B base and 7B-Instruct)

The pretokenizer splits every digit into its own token (`\p{N}`), so a binary string is
one token per bit with no merges:

| string | tokens |
|---|---|
| `0.1011` | `0` `.` `1` `0` `1` `1` (ids 15 13 16 15 16 16) |
| `0.10110111` | `0` `.` then 8 single-bit tokens |
| `1` | `1` (16) |
| `<confidence>0.1011</confidence>` | `<` `confidence` `>` `0` `.` `1` `0` `1` `1` `</` `confidence` `>` |

- With the RLCR prefix `</analysis>\n<confidence>`, appending a binary string never re-merges
  across the boundary (prefix ids unchanged), for `0.1011`, `0.1` and `1`.
- The tree is: `0` → `.` → bits {`0`=15, `1`=16} at each depth, with `</` as the stop token,
  plus the bare `1` leaf. After `0.` the only legal next tokens are 15, 16 and `</`.
- Caveat: binary strings like `0.1011` are also valid decimals (0.1011). The prompt must say
  the number is binary, or the model will read it as a decimal. Base and Instruct priors
  over these strings are probably decimal-shaped. Measure that before RL.

## Prior work

Podcast source: Paper Trail episode 6, "numbers digit by digit"
(`~/projects/ai-post-transformers/drafts/paper-trail/6-numbers-digit-by-digit`, published as
"Decoding-Based Regression: Training Language Models to Write Numbers"). It covered:

1. **Song & Bahri, Decoding-based Regression** (TMLR 2025, arXiv 2501.19383). Normalized
   tokenization: scale the target to [0,1] and write fixed-length digits in base B (binary
   included). A number is a path down a tree, and each level is a histogram with twice as many
   bins. Their density-fit bound gives a bias/variance tradeoff in the number of digits;
   about 5 bits is the sweet spot at their larger sample size.
2. **Chen et al., Beyond Token-level Supervision** (ICML 2026, arXiv 2512.06533; GenRe²).
   Sequence-level RL (ReMax, GRPO) on digit decoders. GRPO degrades as the digit base grows
   and falls below the base model at base 10. ReMax is best at every base. This bears on our
   bits-vs-decimal choice.

The episode's own suggestion, untested in either paper: for squared error (Brier), the expected
reward over every leaf depends only on the mean and variance of the leaf distribution. Those
can be accumulated level by level, so exact scoring of a modest-depth binary tree is tractable
while a base-10 tree is not. That is this worktree's hypothesis.

Also relevant:

- **Yan et al., boundary marginalization** (arXiv 2611.02461). Exact likelihood of
  rounded/bounded/censored numeric labels through an AR model's digit tokens. Also gives exact
  distributional queries and unbiased CRPS gradients. It is the closest to "exact computation
  over the digit tree".
- **Zausinger et al., Regress, Don't Guess** (arXiv 2411.02083). A number-token loss that
  is aware of distance.
- **BitTokens** (arXiv 2510.06824). Numbers as binary vectors with a sigmoid head and
  per-bit BCE. The authors note that per-bit loss does not preserve numeric closeness.
- Charton 2022 (sign/exponent/mantissa tokens) and Farebrother et al., *Stop Regressing*
  (histogram/soft-label classification), which the episode cites.

No paper found yet applies binary confidence strings to RL calibration (RLCR, Rewarding Doubt).

## Open design questions

- Fixed depth or a variable-length stop (`</` after any bit)? Variable length makes the leaf
  set a prefix code. Brier with leaf value = the binary fraction (or the interval midpoint?).
- Depth: rlcr21 found a finer grid alone gives no gain (Brier is limited by discrimination),
  so depth 3–5 is probably enough. The motivation is per-step choice structure, not precision.
- Prior: the model has never been trained to write binary confidence. We need an SFT warm start
  or a prompt, and should check the prior before RL (see the pitfalls/confidence-prior episode).

## Format probe (2026-12-01, gpuq run-20261202T030530Z-6a553346c4)

`scripts/format_probe.py`: released RLCR-math model (`big-math-digits-v2-brier-base-tabc`), 200 greedy dev
rollouts (accuracy 0.66), cut after `</analysis>\n`, with the system prompt's confidence clause rewritten per format.
Teacher-forced exact scoring of all 4-bit leaves (16 values, n/16). "forced" = renormalize each branching choice over
the legal children, which is what a policy confined to the format starts from. Reference = decimal E[conf].

| format | example | log10 mass | rho(E_forced, dec) | mean abs diff | AUROC | H forced (bits) |
|---|---|---|---|---|---|---|
| dec (reference) | `0.8` | 0.00 | 0.99 | 0 | 0.684 | 0.02 |
| bin_frac | `0.1011` (with example) | -0.02 | 0.58 | 0.115 | 0.591 | 1.30 |
| bin_frac_noex | `0.1011` (no example) | -0.94 | 0.34 | 0.130 | 0.528 | 1.15 |
| py_literal | `0b1011` | -0.00 | 0.79 | 0.061 | 0.629 | 1.17 |
| bits_tag | `<confidence_bits>1011` | -0.03 | 0.84 | 0.079 | 0.684 | 1.91 |
| words | `one zero one one` | -1.10 | 0.18 | 0.126 | 0.555 | 2.51 |
| bisect | `above 1/2? yes` x4 | -3.08 | 0.89 | 0.062 | 0.686 | 1.82 |
| frac16 (control, not bitwise) | `11/16` | -0.10 | 0.82 | 0.083 | 0.699 | 1.44 |

Read: format matters a lot. `0.bbbb` is the worst numeric option: the `0.` prefix probably primes a decimal
reading. Spelled-out words are worst overall. Bisection and bare bits in their own tag keep the model's ranking
(rho 0.84–0.89) and match decimal AUROC. Bits_tag costs 1 token per bit at mass ~1. Bisect has 30+ forced
tokens with low free-running mass, which is irrelevant once the thresholds are forced. All binary formats are
far less peaked than decimal (1.2–1.9 vs 0.02 bits), which leaves room to explore but also means the model is
unsure of the conversion. n=200, one model: AUROC SE is about 0.04, so AUROC differences under ~0.08 are noise.

### RLVR-math (2026-12-01, run-20261202T033439Z-7d31d6a365)

`scripts/format_probe_rlvr.sh`: `big-math-digits-v2-correctness` on its own words-only analyses (math_prompts
"control" prompt, regen run 636fd3e715), 297 dev rows, accuracy 0.616. Here the decimal reference is nearly
constant (mode "1.0" in 281/297 rows, mean E 0.99), so agreement with decimal means little. AUROC and Brier of
E_forced matter more.

| format | log10 mass | AUROC | Brier(E_forced) | mean E | H forced | modal leaf |
|---|---|---|---|---|---|---|
| dec | -0.00 | 0.682 | 0.369 | 0.99 | 0.20 | 1.0 (281/297) |
| bin_frac `0.1011` | -3.49 | 0.679 | 0.303 | 0.89 | 1.01 | 1111 (245) |
| py_literal `0b1011` | -6.41 | 0.677 | 0.322 | 0.92 | 0.22 | 1111 (285) |
| bits_tag | -2.93 | 0.654 | 0.244 | 0.77 | 2.22 | 1111 (145), 1100/1101 (117) |
| bisect | -2.62 | 0.591 | 0.272 | 0.82 | 1.80 | 1111 (181), 1010 (94) |
| words | -4.35 | 0.583 | 0.243 | 0.72 | 2.11 | 1011 (175) |
| frac16 | -5.95 | 0.688 | 0.315 | 0.92 | 1.11 | 15/16 (214) |

Caveats from the modal leaves (both models):
- **Copying the example.** The bisect prompt's example is 1010, and 1010 is the modal leaf for RLCR (125/200) and
  common for RLVR (94). bin_frac's modal leaf on RLCR is 1010 (189/200), right next to its 1011 example. So bisect's
  high agreement on RLCR partly reflects the example. bits_tag and py_literal (example 1011) peak at 1100 = 0.75
  instead: a real conversion of the model's typical "0.8".
- **RLVR ignores every binary instruction** (mass 1e-3..1e-6): it wants to write its decimal. Using the format
  needs a forced tag plus logits constrained to {0,1}, or an SFT warm start.
- RLVR's binary E values are less overconfident than its decimal (bits_tag Brier 0.244 vs 0.369 at about the same AUROC).
  That comes mostly from a lower mean, which calibration RL would get anyway.

Verdict so far: **bits_tag** (`<confidence_bits>1011</confidence_bits>`) is the robust choice. It ranks
well on both models (AUROC = decimal on RLCR, -0.03 on RLVR), has the widest spread (good for exploration),
costs 1 token per bit and shows no example copying. py_literal is as discriminative on RLVR but collapses to 1111
(H 0.22), the confidence-prior trap. Next: example sensitivity of bits_tag (no example / a different example).

### bits_tag example sensitivity (2026-12-01, run-20261202T035016Z-aa8e5d68ea)

`scripts/format_probe_examples.sh`: the same rows, with bits_tag's worked example removed or changed. "rho" is the agreement with the decimal E.

| example | RLCR AUROC | RLCR rho | RLCR modal | RLVR AUROC | RLVR Brier | RLVR mean E | RLVR modal |
|---|---|---|---|---|---|---|---|
| 1011 (11/16, original) | 0.684 | 0.84 | 1100 (100) | 0.654 | 0.244 | 0.77 | 1111 (145) |
| none | 0.686 | 0.83 | 1100 (85) | 0.646 | 0.229 | 0.70 | 1100 (225) |
| 1101 (13/16) | 0.678 | 0.83 | 1100 (116) | 0.645 | 0.258 | 0.81 | 1111 (219) |
| 0110 (3/8) | 0.678 | 0.86 | 1100 (88) | 0.524 | 0.286 | 0.40 | 0111 (126) |
| 0011 (3/16) | 0.684 | 0.85 | 1100 (109) | 0.483 | 0.365 | 0.27 | 0001 (81) |

The RLCR model (calibration-trained) ignores the example: same AUROC and same modal leaf 1100 every time, with only a
small pull toward a low example (about 33 rows at 0110). RLVR anchors on the example's leading bits: a low example drags
its mean to 0.27–0.40 and destroys ranking (AUROC about 0.5). With high examples or none it keeps AUROC about 0.65.
**Use no example**: it does as well as the best example on both models, has the lowest RLVR Brier, and can't
anchor. If an example is needed for format adherence, put it in the high region (>= 1/2) or vary it per prompt.

## Step 0: does a wide starting q prevent the early collapse? (2026-12-01, no GPU)

`scripts/q_trajectory.py` reads the per-row q dumps of the Stage B runs (rlcr11 B2 exact 924698fd06, B0 sampled
c337eaf8f4; digit9-stop f4ce4fc0e4 / 517ab6a63f; same seeds and configs). Exact arms, training rows:

| steps | rlcr11 H (bits) | rlcr11 sd(E) | rlcr11 AUROC | digit9 H | digit9 sd(E) | digit9 AUROC |
|---|---|---|---|---|---|---|
| 1-10 | 0.58 | 0.072 | 0.62 | 1.27 | 0.139 | 0.57 |
| 51-75 | 0.39 | 0.107 | 0.66 | 0.20 | 0.043 | 0.62 |
| 76-100 | 0.53 | 0.111 | 0.67 | 0.21 | 0.048 | 0.60 |
| 101-150 | 0.89 | 0.205 | 0.74 | 0.36 | 0.127 | 0.60 |
| 201-300 | 0.66 | 0.252 | 0.80 | 0.25 | 0.132 | 0.68 |
| 401-600 | 0.45 | 0.270 | 0.82 | 0.41 | 0.258 | 0.80 |

At steps 51–100, 77–80% of rows put their mode on one level near the base rate (rlcr11 0.6, digit9 5/9) in both formats.
digit9 started with twice rlcr11's entropy (1.27 vs 0.58 bits) and still collapsed harder (sd(E) 0.04 vs 0.11) and
escaped ~150 steps later. **A wide start does not prevent the collapse**, so bits' ~2-bit start is not
a reason to expect gains. The two parametrizations are nearly the same (one ~10-way softmax), yet they
diverge a lot, so single-seed Stage A screens of a parametrization change are fragile.

## Step 1: HotpotQA format probe (2026-12-01, runs b6c71280b0 and 6e34ace7a4)

`scripts/format_probe_hotpot.sh` / `format_probe_hotpot2.sh`, 300 greedy dev rows per model, decimal reference in
the hotpot spelling ` 0.95 </` (`--dec-spaced`). Selected rows (full tables in the run dirs):

| format | RLVR-hotpot AUROC | RLVR mass (log10) | RLVR mean E | RLCR-hotpot AUROC | RLCR mean E |
|---|---|---|---|---|---|
| dec (reference) | 0.583 | -0.01 | 0.95 | 0.829 | 0.53 |
| bits_tag_noex (`1011`) | 0.564 | -1.73 | 0.26 | 0.758 | 0.29 |
| **bits_tag_noex_sp (` 1011 </`)** | **0.653** | **-0.15** | 0.30 | 0.787 | 0.33 |
| bits_sp, no "4 bits here" placeholder | 0.571 | -3.10 | 0.26 | 0.741 | 0.29 |
| bits_sp, "four" instead of "4" | 0.584 | -3.23 | 0.28 | 0.739 | 0.29 |
| bisect | 0.668 | -1.21 | 0.81 | 0.774 | 0.63 |
| frac16 | 0.634 | -3.44 | 0.79 | 0.796 | 0.34 |

- On HotpotQA every bits prompt puts its mode on **0100** (276–299/300) in both models, a low offset (mean E ~0.28).
  It is not a copy of the "4 bits here" placeholder: removing every 4 keeps the mode and drops adherence ~1000x.
- The spaced spelling (the hotpot models' own `<confidence> 0.95 </confidence>` style) keeps mass ~0.7 and ranks best:
  on RLVR-hotpot (the training init) it ranks *above* decimal at init (0.653 vs 0.583). On calibrated RLCR-hotpot,
  converting to bits costs ranking (0.787 vs 0.829).
- Chosen for training: `--scorer bits4` = the no-example bits prompt, spaced candidates, values n/15.

## Stage A screen: pause vs no pause, and bits4 (queued 2026-12-01)

Hypothesis (user): more computation per output (more forward positions before/within the confidence) allows a more
accurate confidence, like looped transformers or spelling a word with more tokens. Design: Stage A at prereg A2
(lr 1.6e-4, W 0.016, F 0.063, exact), RLVR-hotpot, 4k cached questions, 1000 steps, teacher-forced dev eval
(500 rows) every 100 steps (`scripts/stageA_run.sh`), 2 seeds (102, 1102) per arm:
- `rlcr11`: baseline.
- `rlcr11-pause8`: rlcr11 with 8 forced `.` tokens between `<confidence>` and the value (appended inside the scorer;
  rows, answer KL and ref cache untouched). Starts with format mass 0.002 (vs 0.20): dots are unnatural, learned in steps.
- `bits4`: rows re-posed under the bits prompt (`src/rlcr_exact/bits.py`), 16 leaves n/15 through
  ` </confidence_bits><|endoftext|>`, own reference cache (`ref_topk.py --bits4`, `scripts/ref_topk_bits4.sh`).
  Same 993 dev rows and labels as rlcr11.
Caveat: the bits put their extra positions after the coarse (Brier-dominant) decision; pause puts them before it.
Reading: pause vs rlcr11 tests compute-before-decision; bits vs pause tests whether place value adds anything.
Seed noise ~0.02 dev Brier: 2 seeds is a screen.

### Results (finished 2026-12-02 11:20 AM PT; all 6 runs exit 0; experiment `bitwise-conf-stageA`)

Dev expected Brier / AUROC (500 rows, teacher-forced on the frozen answers):

| step | rlcr11 s102 | rlcr11 s1102 | pause8 s102 | pause8 s1102 | bits4 s102 | bits4 s1102 |
|---|---|---|---|---|---|---|
| 0 | .410/.589 | .410/.589 | .380/.632 | .380/.632 | .278/.601 | .278/.601 |
| 100 | .232/.722 | .234/.712 | .239/.702 | .228/.740 | .246/.616 | .244/.604 |
| 300 | .207/.784 | .208/.805 | .207/.774 | .212/.806 | .244/.618 | .246/.613 |
| 500 | .197/.803 | .189/.810 | .195/.806 | .191/.808 | .239/.629 | .241/.622 |
| 700 | .181/.823 | .184/.823 | .183/.820 | .181/.825 | .201/.784 | .206/.776 |
| 900 | .200/.833 | .181/.833 | .203/.834 | .178/.838 | .224/.800 | .194/.809 |
| 1000 | .174/.839 | .188/.833 | .175/.838 | .186/.833 | .182/.820 | .199/.820 |

Runs: rlcr11 3f62978304 / aaf0c0a795, pause8 1ec64e78ad / bc26f7b2df, bits4 9ea96832a3 / ba8a37fc1d
(bits ref cache c9ec7cf647).

- **pause8 = rlcr11.** Same curve within seed noise on both seeds (final AUROC .838 vs .839, .833 vs .833).
  Eight inert forced tokens before the value add nothing in Stage A. Fewer pauses can only move toward rlcr11
  (pause0 = rlcr11), so a pause-count sweep is not worth running.
- **bits4 starts best and learns slowest, reproducibly.** Step-0 Brier .278 (it starts near-uniform, E ~0.35-0.5),
  then AUROC sits at ~.61 for ~550 steps on BOTH seeds and escapes at step 550-700 on both, ending ~.02 AUROC behind.
  No schedule changes then (lr, floor beta constant; checked the train logs). q is not collapsed onto a level
  (dev level entropy 2.5-2.65 nats of ln16 = 2.77; rlcr11 2.1-2.25 of ln11 = 2.40, a similar fraction): it is a
  flat, near-uniform q whose mean barely moves with correctness; H(b1) stays ~0.9-0.97 bits until the escape.
  Floor/objective gradient ratio is similar to rlcr11's (4-8x), so the floor is not obviously stronger for bits.
- Open causes for the bits plateau: the 4-decision tree (E moves mainly via b1); the re-posed rollouts (analysis
  written under the decimal prompt); A2 hparams were selected for rlcr11, not bits4. Next if pursued: a small
  bits4-only jitter sweep around A2 (lr, F) before any tree-aware floor.

## bits4 sweep (launched 2026-12-03 5:29 PM PT, experiment `bitwise-conf-sweep`, gpuq --priority low)

Smoke run-20261204T012602Z-17e97cbed6 (bits4 + warm-ce; continue from a step-1000 adapter): both exit 0.
All seed 102, W 0.016, 1600 steps (epoch 2 starts at step 1000), saves at 1000 and 1600, dev eval every 100.
warm-ce = cross-entropy to each question's k-of-8 Beta posterior over the levels, 0.1 annealed to 0 over the run.
Plan: cancel a bits run whose dev AUROC is still ~0.62 at step 800.

| id | run | scorer | lr | F | warm-ce | tests |
|---|---|---|---|---|---|---|
| g0 | 99e0dfb8df | bits4, s102 continued 1000->1600 | 1.6e-4 | .063 | - | more steps alone |
| g5 | ef710a2dd9 | bits4 | 1.6e-4 | .063 | 0.1 | empirical-correctness target |
| g7 | 9febf4f11c | rlcr11 | 1.6e-4 | .063 | 0.1 | target on decimal (control) |
| g1 | 4d812c87f5 | bits4 | 2.5e-4 | .063 | - | lr |
| g6 | 1965cfcc5f | bits4 | 2.5e-4 | .063 | 0.1 | target + lr |
| g3 | 9db7c68ec1 | bits4 | 2.5e-4 | .02 | - | floor |
| g2 | cd919b3cd9 | bits4 | 4e-4 | .063 | - | lr |
| g4 | f991f31eed | bits4 | 4e-4 | .02 | - | lr + floor |

### bits4 sweep results (all 8 exit 0; finished 2026-12-05 ~1:30 AM PT)

Dev (500 rows, teacher-forced), expected-confidence metrics. Escape = first eval with AUROC > 0.70.
Late = mean over the dev evals at steps 1200-1600 (g0: its continuation steps 1200-1600 of the s102 run).
Extractor: `scripts/bits4_sweep_curves.py OUT.json` (run from /data/gpuq-runs/rrenaud).
Plots: https://claude.ai/artifact/4mdUcQFSqfTcghGPe1D1XA (template `scripts/sweep_page/template.html`).

| id | config | escape | AUROC@1000 | AUROC@1600 | late Brier | late AUROC | late ECE | late answer KL |
|---|---|---|---|---|---|---|---|---|
| A2 rlcr11 s102 | rlcr11 lr1.6 | 100 | .839 | - | - | - | - | - |
| g7 | rlcr11 lr1.6 warm | 100 | .837 | .846 | .175 | .841 | .099 | .19 |
| A2 bits4 s102 + g0 | bits4 lr1.6 | 600 | .820 | .833 | .185 | .826 | .116 | .15 |
| g5 | bits4 lr1.6 warm | 600 | .828 | .841 | .177 | .838 | .104 | .18 |
| g1 | bits4 lr2.5 | 500 | .836 | .850 | .179 | .844 | .122 | .24 |
| g6 | bits4 lr2.5 warm | 400 | .839 | .849 | .176 | .845 | .114 | .25 |
| g3 | bits4 lr2.5 F.02 | 400 | .838 | .847 | **.169** | .845 | **.080** | .28 |
| g2 | bits4 lr4 | 500 | .831 | .846 | .178 | .841 | .109 | .39 |
| g4 | bits4 lr4 F.02 | 400 | .835 | .840 | .173 | .839 | .097 | .49 |

Reads (single seed 102; seed noise ~±.01 AUROC, ±.015 Brier):
- lr is the plateau knob: 1.6e-4 escapes at 600, 2.5e-4 at 400-500. 4e-4 escapes no earlier (400-500), dips at step 800
  (g2 .786), and roughly doubles answer KL (.39-.49 vs .24-.28) without better late metrics. 2.5e-4 is the sweet spot.
- At lr 2.5e-4 bits4 reaches or passes rlcr11 at lr 1.6e-4 (late AUROC .844-.845 vs .841). Caveat: rlcr11 was not run at 2.5e-4,
  so this does not show bits4 > rlcr11.
- warm-ce: small late gain at lr 1.6e-4 (Brier .185 -> .177, AUROC .826 -> .838), ~nothing at 2.5e-4 (g6 vs g1), and
  rlcr11 + warm (g7) is about the same as rlcr11 A2. It does not shorten the plateau by much (600 -> 600; 500 -> 400).
- Floor F .02 lowers Brier and ECE at both lrs (g3 vs g1: .169 vs .179, ECE .080 vs .122; g4 vs g2: .173 vs .178). Lower
  level entropy (2.17 vs 2.54). Best overall config: g3 (lr 2.5e-4, F .02).
- No epoch-2 degradation in any run; 1000 -> 1600 adds ~+.01 AUROC.
Candidate next steps (not run): g3 config on a second seed, and rlcr11 at lr 2.5e-4 / F .02 as the matched control.

### warm-ce note (2026-12-05)
Paired seed-102 comparisons: warm-ce 0.1 (annealed over the run) lowers dev Brier by ~0.005-0.012 from step ~600 on in all
three pairs (bits4 lr 1.6e-4, bits4 lr 2.5e-4, rlcr11), and helps AUROC through the plateau at lr 2.5e-4; the gain fades
by step 1600. Stage B has only seen warm-ce 1.0 x 50 on the sampled arm (pitfalls-B: hurt). For future Stage B
hparams, a low warm-ce (~0.03-0.1) is worth considering; not run now (user, 2026-12-05).

### Stage B bits4 (online, prereg B2: lr 2.4e-4, W 0.0054, seed 202), 2026-12-05/06

- **F=0 (prereg default), run-20261205T194523Z-2312f9e210: collapsed.** q became a point mass at level 7 (0.467) by step 30, jumped to level 10 (0.667) around step 270 and stayed; fresh AUROC 0.33-0.62. Preempted at step 830 and cancelled; no dev eval. About 8.5 GPU-h spent with no abort rule.
- **F=0.02 (deviation knob), run-20261206T052913Z-cd72dcd7a3, 150-step screen: no collapse** (max level p <= 0.27). Dev (greedy, prereg_eval --bits4, 500 q):

| step | bits4 F.02 Brier / AUROC / ECE | rlcr11 B2 s202 | rlcr11 B2 s1202 |
|---|---|---|---|
| 50 | .243 / .568 / .019 | .238 / .585 / .014 | .250 / .500 / .024 |
| 100 | .235 / .644 / .035 | .220 / .712 / .071 | .249 / .502 / .043 |
| 150 | .237 / .623 / .050 | .188 / .790 / .064 | .249 / .502 / .037 |

Read: the floor fixes the collapse; discrimination is between the two rlcr11 B2 seeds (s1202 itself is flat at .50 on dev) and behind s202 by 150. Accuracy unchanged (~.53). The run kept its resume state, so CONTINUE= can extend it.

- **F=0.02 continued 150 -> 400** (run-20261206T184520Z-027c7e6bc6, exit 0, finished 2026-12-08 6:41 PM PT after 2 requeues). Dev Brier / AUROC / ECE:

| step | bits4 F.02 | rlcr11 B2 s202 | rlcr11 B2 s1202 |
|---|---|---|---|
| 200 | .229 / .663 / .055 | .173 / .822 | .250 / .500 |
| 250 | .241 / .598 / .089 | .203 / .805 | .243 / .589 |
| 300 | .233 / .640 / .076 | .163 / .832 | .220 / .726 |
| 350 | .223 / .687 / .089 | .159 / .845 | .201 / .791 |
| 400 | **.182 / .792 / .038** | .174 / .826 | .178 / .810 |

Read: bits4 escapes late (dev jump between 350 and 400; fresh AUROC .70 by ~300, .76 by 400), like its Stage A plateau. At 400 it is within ~.01 Brier of both rlcr11 seeds, AUROC ~.02-.03 behind, ECE best of the three. Accuracy flat (~.52-.54). One seed; resume state kept for CONTINUE=.
