# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T174523Z-b57a7859cd/probes/probes.parquet

47 rollouts, 243 cuts, 2170 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.468, median thinking tokens 348, gold mentioned in thinking 0.532

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 47 | 0.449 | 0.383 | 0.726 | 0.205 | 0.468 | 0.447 | 0.695 |
| (0.0, 0.2] | 27 | 0.296 | 0.333 | 0.660 | 0.082 | 0.370 | 0.518 | 0.494 |
| (0.2, 0.4] | 31 | 0.352 | 0.290 | 0.760 | 0.095 | 0.548 | 0.479 | 0.768 |
| (0.4, 0.6] | 33 | 0.395 | 0.394 | 0.925 | 0.050 | 0.818 | 0.439 | 0.688 |
| (0.6, 0.8] | 40 | 0.418 | 0.400 | 0.904 | 0.058 | 0.850 | 0.410 | 0.698 |
| (0.8, 1.0] | 18 | 0.337 | 0.333 | 0.992 | 0.010 | 0.944 | 0.556 | 0.486 |
| 1 (end) | 47 | 0.471 | 0.468 | 0.987 | 0.017 | 1.000 | 0.393 | 0.758 |

free-run stated confidence at the end: Brier 0.340, AUROC 0.729 (forced end: Brier 0.393, AUROC 0.758)

### Start vs end of thinking

- gold greedy: 0.383 at t=0 -> 0.468 at the end; wrong->right 0.128, right->wrong 0.043
- p_gold: mean 0.449 -> 0.471; rose > 0.1 on 0.191, fell > 0.1 on 0.277

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.32 of the thinking (token 125 of 325); final answer right on 0.880

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 5 | 0.362 | 0.400 | 0.400 |
| -256..-129 | 12 | 0.451 | 0.417 | 0.833 |
| -128..-65 | 16 | 0.781 | 0.750 | 0.936 |
| -64..-1 | 16 | 0.588 | 0.562 | 0.931 |
| 0..63 | 12 | 0.706 | 0.667 | 0.984 |
| 64..127 | 15 | 0.805 | 0.800 | 0.868 |
| 128..255 | 28 | 0.926 | 0.929 | 0.876 |
| >=256 | 17 | 0.832 | 0.824 | 0.780 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 143 | 0.609 | nan | 0.532 | 0.689 |
| end | 143 | 0.623 | 0.706 | 0.617 | 0.597 |

## gen_dev

accuracy 0.250, median thinking tokens 412, gold mentioned in thinking 0.250

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.324 | 0.250 | 1.000 | 0.098 | 0.562 | 0.625 | 0.771 |
| (0.0, 0.2] | 12 | 0.269 | 0.250 | 1.000 | 0.025 | 0.583 | 0.667 | 0.741 |
| (0.2, 0.4] | 10 | 0.320 | 0.300 | 1.000 | 0.150 | 0.300 | 0.595 | 0.750 |
| (0.4, 0.6] | 14 | 0.215 | 0.214 | 1.000 | 0.001 | 0.786 | 0.607 | 0.909 |
| (0.6, 0.8] | 14 | 0.214 | 0.214 | 1.000 | 0.000 | 0.929 | 0.483 | 0.909 |
| (0.8, 1.0] | 6 | 0.167 | 0.167 | 1.000 | 0.000 | 1.000 | 0.717 | 1.000 |
| 1 (end) | 16 | 0.250 | 0.250 | 1.000 | 0.000 | 1.000 | 0.486 | 0.917 |

free-run stated confidence at the end: Brier 0.474, AUROC 0.781 (forced end: Brier 0.486, AUROC 0.917)

### Start vs end of thinking

- gold greedy: 0.250 at t=0 -> 0.250 at the end; wrong->right 0.000, right->wrong 0.000
- p_gold: mean 0.324 -> 0.250; rose > 0.1 on 0.000, fell > 0.1 on 0.312

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.21 of the thinking (token 64 of 427); final answer right on 1.000

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -128..-65 | 4 | 1.000 | 1.000 | 1.000 |
| -64..-1 | 2 | 1.000 | 1.000 | 1.000 |
| 0..63 | 2 | 1.000 | 1.000 | 1.000 |
| 64..127 | 2 | 1.000 | 1.000 | 1.000 |
| 128..255 | 5 | 1.000 | 1.000 | 0.999 |
| >=256 | 5 | 1.000 | 1.000 | 0.999 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 51 | 0.552 | nan | 0.537 | 0.566 |
| end | 51 | 0.673 | 0.929 | 0.649 | 0.456 |

## gen_test_heldout_flat

accuracy 0.533, median thinking tokens 323, gold mentioned in thinking 0.600

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 15 | 0.476 | 0.400 | 0.738 | 0.176 | 0.400 | 0.400 | 0.482 |
| (0.0, 0.2] | 5 | 0.428 | 0.600 | 0.732 | 0.226 | 0.000 | 0.600 | 0.000 |
| (0.2, 0.4] | 11 | 0.463 | 0.364 | 0.849 | 0.000 | 0.818 | 0.447 | 0.767 |
| (0.4, 0.6] | 7 | 0.540 | 0.571 | 0.996 | 0.198 | 0.857 | 0.426 | 0.917 |
| (0.6, 0.8] | 13 | 0.614 | 0.615 | 0.998 | 0.166 | 0.923 | 0.379 | 0.619 |
| (0.8, 1.0] | 2 | 0.500 | 0.500 | 1.000 | 0.000 | 1.000 | 0.487 | 0.000 |
| 1 (end) | 15 | 0.554 | 0.533 | 0.999 | 0.046 | 1.000 | 0.372 | 0.661 |

free-run stated confidence at the end: Brier 0.328, AUROC 0.661 (forced end: Brier 0.372, AUROC 0.661)

### Start vs end of thinking

- gold greedy: 0.400 at t=0 -> 0.533 at the end; wrong->right 0.133, right->wrong 0.000
- p_gold: mean 0.476 -> 0.554; rose > 0.1 on 0.267, fell > 0.1 on 0.200

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.39 of the thinking (token 140 of 323); final answer right on 0.889

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -256..-129 | 7 | 0.549 | 0.571 | 1.000 |
| -128..-65 | 5 | 0.876 | 0.800 | 1.000 |
| -64..-1 | 5 | 0.833 | 0.800 | 1.000 |
| 0..63 | 5 | 0.799 | 0.800 | 0.986 |
| 64..127 | 6 | 0.831 | 0.833 | 0.996 |
| 128..255 | 9 | 0.887 | 0.889 | 0.949 |
| >=256 | 3 | 1.000 | 1.000 | 0.894 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 46 | 0.570 | nan | 0.561 | 0.697 |
| end | 46 | 0.557 | 0.609 | 0.485 | 0.634 |

## gen_test_seen_flat

accuracy 0.625, median thinking tokens 357, gold mentioned in thinking 0.750

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.548 | 0.500 | 0.606 | 0.450 | 0.438 | 0.312 | 0.833 |
| (0.0, 0.2] | 10 | 0.262 | 0.300 | 0.427 | 0.097 | 0.300 | 0.300 | 0.640 |
| (0.2, 0.4] | 10 | 0.263 | 0.200 | 0.507 | 0.101 | 0.500 | 0.400 | 0.708 |
| (0.4, 0.6] | 12 | 0.521 | 0.500 | 0.862 | 0.042 | 0.833 | 0.251 | 0.543 |
| (0.6, 0.8] | 13 | 0.440 | 0.385 | 0.770 | 0.056 | 0.692 | 0.363 | 0.595 |
| (0.8, 1.0] | 10 | 0.407 | 0.400 | 0.988 | 0.020 | 0.900 | 0.473 | 0.500 |
| 1 (end) | 16 | 0.615 | 0.625 | 0.973 | 0.017 | 1.000 | 0.320 | 0.750 |

free-run stated confidence at the end: Brier 0.217, AUROC 0.792 (forced end: Brier 0.320, AUROC 0.750)

### Start vs end of thinking

- gold greedy: 0.500 at t=0 -> 0.625 at the end; wrong->right 0.250, right->wrong 0.125
- p_gold: mean 0.548 -> 0.615; rose > 0.1 on 0.312, fell > 0.1 on 0.312

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.30 of the thinking (token 98 of 357); final answer right on 0.833

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 5 | 0.362 | 0.400 | 0.400 |
| -256..-129 | 5 | 0.313 | 0.200 | 0.600 |
| -128..-65 | 7 | 0.588 | 0.571 | 0.854 |
| -64..-1 | 9 | 0.359 | 0.333 | 0.878 |
| 0..63 | 5 | 0.495 | 0.400 | 0.976 |
| 64..127 | 7 | 0.726 | 0.714 | 0.721 |
| 128..255 | 14 | 0.925 | 0.929 | 0.786 |
| >=256 | 9 | 0.683 | 0.667 | 0.620 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 46 | 0.719 | nan | 0.609 | 0.835 |
| end | 46 | 0.635 | 0.604 | 0.701 | 0.742 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 15 | 0.575 | 0.431 |
| gen_test_heldout_flat | own_conf_end | 15 | 0.511 | 0.562 |
| gen_test_heldout_flat | stated | 15 | 0.455 | 0.593 |
| gen_test_heldout_flat | p_gold_t0 | 15 | 0.251 | 0.738 |
| gen_test_seen_flat | own_conf_t0 | 16 | 0.336 | 0.717 |
| gen_test_seen_flat | own_conf_end | 16 | 0.326 | 0.653 |
| gen_test_seen_flat | stated | 16 | 0.277 | 0.683 |
| gen_test_seen_flat | p_gold_t0 | 16 | 0.291 | 0.674 |

