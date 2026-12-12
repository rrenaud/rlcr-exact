# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T172805Z-f5ddb1e27e/probes/probes.parquet

47 rollouts, 243 cuts, 2187 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.404, median thinking tokens 373, gold mentioned in thinking 0.489

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 47 | 0.459 | 0.489 | 0.717 | 0.284 | 0.404 | 0.553 | 0.686 |
| (0.0, 0.2] | 24 | 0.243 | 0.250 | 0.412 | 0.198 | 0.250 | 0.747 | 0.526 |
| (0.2, 0.4] | 38 | 0.316 | 0.316 | 0.847 | 0.071 | 0.605 | 0.556 | 0.795 |
| (0.4, 0.6] | 36 | 0.349 | 0.333 | 1.000 | 0.063 | 0.861 | 0.425 | 0.822 |
| (0.6, 0.8] | 32 | 0.345 | 0.344 | 0.999 | 0.048 | 0.938 | 0.355 | 0.791 |
| (0.8, 1.0] | 19 | 0.263 | 0.263 | 1.000 | 0.000 | 1.000 | 0.367 | 0.814 |
| 1 (end) | 47 | 0.407 | 0.404 | 0.999 | 0.005 | 1.000 | 0.429 | 0.855 |

free-run stated confidence at the end: Brier 0.366, AUROC 0.762 (forced end: Brier 0.429, AUROC 0.855)

### Start vs end of thinking

- gold greedy: 0.489 at t=0 -> 0.404 at the end; wrong->right 0.106, right->wrong 0.191
- p_gold: mean 0.459 -> 0.407; rose > 0.1 on 0.149, fell > 0.1 on 0.383

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 91 of 373); final answer right on 0.826

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 1 | 0.999 | 1.000 | 0.002 |
| -256..-129 | 10 | 0.458 | 0.400 | 0.900 |
| -128..-65 | 15 | 0.689 | 0.733 | 0.933 |
| -64..-1 | 13 | 0.704 | 0.692 | 0.923 |
| 0..63 | 12 | 0.774 | 0.750 | 0.914 |
| 64..127 | 9 | 0.888 | 0.889 | 0.999 |
| 128..255 | 22 | 0.909 | 0.909 | 0.945 |
| >=256 | 17 | 0.764 | 0.765 | 0.895 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 146 | 0.590 | nan | 0.513 | 0.685 |
| end | 146 | 0.650 | 0.786 | 0.626 | 0.572 |

## gen_dev

accuracy 0.250, median thinking tokens 392, gold mentioned in thinking 0.250

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.330 | 0.312 | 1.000 | 0.107 | 0.500 | 0.750 | 0.542 |
| (0.0, 0.2] | 12 | 0.112 | 0.083 | 1.000 | 0.031 | 0.417 | 0.910 | 0.818 |
| (0.2, 0.4] | 13 | 0.211 | 0.231 | 1.000 | 0.067 | 0.615 | 0.655 | 1.000 |
| (0.4, 0.6] | 19 | 0.172 | 0.158 | 1.000 | 0.016 | 0.895 | 0.526 | 0.896 |
| (0.6, 0.8] | 12 | 0.084 | 0.083 | 1.000 | 0.000 | 1.000 | 0.449 | 0.818 |
| (0.8, 1.0] | 10 | 0.100 | 0.100 | 1.000 | 0.000 | 1.000 | 0.411 | 1.000 |
| 1 (end) | 16 | 0.250 | 0.250 | 1.000 | 0.000 | 1.000 | 0.553 | 0.938 |

free-run stated confidence at the end: Brier 0.470, AUROC 0.688 (forced end: Brier 0.553, AUROC 0.938)

### Start vs end of thinking

- gold greedy: 0.312 at t=0 -> 0.250 at the end; wrong->right 0.000, right->wrong 0.062
- p_gold: mean 0.330 -> 0.250; rose > 0.1 on 0.000, fell > 0.1 on 0.312

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.21 of the thinking (token 64 of 338); final answer right on 1.000

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -128..-65 | 3 | 1.000 | 1.000 | 1.000 |
| -64..-1 | 2 | 1.000 | 1.000 | 1.000 |
| 0..63 | 2 | 1.000 | 1.000 | 1.000 |
| 64..127 | 1 | 1.000 | 1.000 | 1.000 |
| 128..255 | 4 | 1.000 | 1.000 | 1.000 |
| >=256 | 4 | 1.000 | 1.000 | 0.999 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 51 | 0.525 | nan | 0.556 | 0.521 |
| end | 51 | 0.700 | 0.923 | 0.706 | 0.439 |

## gen_test_heldout_flat

accuracy 0.333, median thinking tokens 354, gold mentioned in thinking 0.533

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 15 | 0.486 | 0.533 | 0.905 | 0.277 | 0.333 | 0.600 | 0.640 |
| (0.0, 0.2] | 2 | 0.833 | 1.000 | nan | 0.833 | 0.000 | 1.000 | nan |
| (0.2, 0.4] | 11 | 0.408 | 0.364 | 0.987 | 0.077 | 0.818 | 0.633 | 0.679 |
| (0.4, 0.6] | 8 | 0.466 | 0.500 | 1.000 | 0.145 | 0.875 | 0.499 | 0.733 |
| (0.6, 0.8] | 7 | 0.568 | 0.571 | 0.997 | 0.246 | 0.857 | 0.426 | 0.917 |
| (0.8, 1.0] | 2 | 0.000 | 0.000 | nan | 0.000 | 1.000 | 0.923 | nan |
| 1 (end) | 15 | 0.343 | 0.333 | 0.998 | 0.015 | 1.000 | 0.508 | 0.900 |

free-run stated confidence at the end: Brier 0.443, AUROC 0.850 (forced end: Brier 0.508, AUROC 0.900)

### Start vs end of thinking

- gold greedy: 0.533 at t=0 -> 0.333 at the end; wrong->right 0.000, right->wrong 0.200
- p_gold: mean 0.486 -> 0.343; rose > 0.1 on 0.067, fell > 0.1 on 0.467

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 136 of 390); final answer right on 0.625

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -256..-129 | 5 | 0.677 | 0.600 | 1.000 |
| -128..-65 | 4 | 0.780 | 1.000 | 1.000 |
| -64..-1 | 4 | 0.992 | 1.000 | 0.998 |
| 0..63 | 4 | 0.748 | 0.750 | 0.995 |
| 64..127 | 4 | 0.750 | 0.750 | 0.999 |
| 128..255 | 5 | 0.798 | 0.800 | 0.966 |
| >=256 | 5 | 0.399 | 0.400 | 0.897 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 49 | 0.575 | nan | 0.474 | 0.731 |
| end | 49 | 0.606 | 0.833 | 0.548 | 0.542 |

## gen_test_seen_flat

accuracy 0.625, median thinking tokens 350, gold mentioned in thinking 0.688

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.562 | 0.625 | 0.511 | 0.649 | 0.375 | 0.312 | 0.733 |
| (0.0, 0.2] | 10 | 0.282 | 0.300 | 0.265 | 0.294 | 0.100 | 0.500 | 0.458 |
| (0.2, 0.4] | 14 | 0.342 | 0.357 | 0.703 | 0.070 | 0.429 | 0.405 | 0.812 |
| (0.4, 0.6] | 9 | 0.620 | 0.556 | 1.000 | 0.144 | 0.778 | 0.146 | 0.900 |
| (0.6, 0.8] | 13 | 0.466 | 0.462 | 0.999 | 0.008 | 0.923 | 0.231 | 0.810 |
| (0.8, 1.0] | 7 | 0.571 | 0.571 | 1.000 | 0.000 | 1.000 | 0.145 | 0.833 |
| 1 (end) | 16 | 0.625 | 0.625 | 1.000 | 0.000 | 1.000 | 0.231 | 0.783 |

free-run stated confidence at the end: Brier 0.189, AUROC 0.775 (forced end: Brier 0.231, AUROC 0.783)

### Start vs end of thinking

- gold greedy: 0.625 at t=0 -> 0.625 at the end; wrong->right 0.312, right->wrong 0.312
- p_gold: mean 0.562 -> 0.625; rose > 0.1 on 0.375, fell > 0.1 on 0.375

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 89 of 324); final answer right on 0.909

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 1 | 0.999 | 1.000 | 0.002 |
| -256..-129 | 5 | 0.239 | 0.200 | 0.800 |
| -128..-65 | 8 | 0.527 | 0.500 | 0.875 |
| -64..-1 | 7 | 0.454 | 0.429 | 0.857 |
| 0..63 | 6 | 0.716 | 0.667 | 0.832 |
| 64..127 | 4 | 0.999 | 1.000 | 0.998 |
| 128..255 | 13 | 0.924 | 0.923 | 0.921 |
| >=256 | 8 | 0.875 | 0.875 | 0.841 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 46 | 0.694 | nan | 0.510 | 0.833 |
| end | 46 | 0.654 | 0.718 | 0.663 | 0.746 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 15 | 0.575 | 0.439 |
| gen_test_heldout_flat | own_conf_end | 15 | 0.523 | 0.495 |
| gen_test_heldout_flat | stated | 15 | 0.473 | 0.419 |
| gen_test_heldout_flat | p_gold_t0 | 15 | 0.254 | 0.733 |
| gen_test_seen_flat | own_conf_t0 | 16 | 0.398 | 0.686 |
| gen_test_seen_flat | own_conf_end | 16 | 0.306 | 0.736 |
| gen_test_seen_flat | stated | 16 | 0.271 | 0.715 |
| gen_test_seen_flat | p_gold_t0 | 16 | 0.310 | 0.652 |

