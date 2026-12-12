# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T091739Z-e53e98cba7/probes/probes.parquet

46 rollouts, 216 cuts, 1870 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.457, median thinking tokens 362, gold mentioned in thinking 0.500

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 46 | 0.467 | 0.478 | 0.716 | 0.257 | 0.457 | 0.478 | 0.636 |
| (0.0, 0.2] | 25 | 0.373 | 0.360 | 0.731 | 0.093 | 0.520 | 0.520 | 0.468 |
| (0.2, 0.4] | 28 | 0.437 | 0.393 | 0.755 | 0.119 | 0.536 | 0.493 | 0.643 |
| (0.4, 0.6] | 27 | 0.453 | 0.444 | 0.954 | 0.052 | 0.852 | 0.490 | 0.650 |
| (0.6, 0.8] | 31 | 0.547 | 0.548 | 0.998 | 0.066 | 0.935 | 0.396 | 0.646 |
| (0.8, 1.0] | 13 | 0.461 | 0.462 | 0.998 | 0.000 | 1.000 | 0.558 | 0.310 |
| 1 (end) | 46 | 0.459 | 0.457 | 0.999 | 0.006 | 1.000 | 0.444 | 0.705 |

free-run stated confidence at the end: Brier 0.389, AUROC 0.627 (forced end: Brier 0.444, AUROC 0.705)

### Start vs end of thinking

- gold greedy: 0.478 at t=0 -> 0.457 at the end; wrong->right 0.109, right->wrong 0.130
- p_gold: mean 0.467 -> 0.459; rose > 0.1 on 0.174, fell > 0.1 on 0.326

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 106 of 360); final answer right on 0.913

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 2 | 0.532 | 0.500 | 0.999 |
| -256..-129 | 11 | 0.412 | 0.455 | 1.000 |
| -128..-65 | 18 | 0.704 | 0.611 | 0.999 |
| -64..-1 | 11 | 0.798 | 0.909 | 1.000 |
| 0..63 | 13 | 0.844 | 0.846 | 0.992 |
| 64..127 | 12 | 0.917 | 0.917 | 0.958 |
| 128..255 | 26 | 0.999 | 1.000 | 0.931 |
| >=256 | 16 | 0.934 | 0.938 | 0.937 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 139 | 0.602 | nan | 0.508 | 0.692 |
| end | 139 | 0.599 | 0.699 | 0.575 | 0.569 |

## gen_dev

accuracy 0.267, median thinking tokens 373, gold mentioned in thinking 0.267

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 15 | 0.352 | 0.333 | 1.000 | 0.116 | 0.600 | 0.733 | 0.545 |
| (0.0, 0.2] | 11 | 0.300 | 0.273 | 1.000 | 0.038 | 0.727 | 0.727 | 0.583 |
| (0.2, 0.4] | 9 | 0.349 | 0.333 | 1.000 | 0.163 | 0.222 | 0.755 | 1.000 |
| (0.4, 0.6] | 11 | 0.182 | 0.182 | 1.000 | 0.000 | 0.818 | 0.750 | 1.000 |
| (0.6, 0.8] | 8 | 0.125 | 0.125 | 1.000 | 0.000 | 0.875 | 0.651 | 1.000 |
| (0.8, 1.0] | 8 | 0.125 | 0.125 | 1.000 | 0.000 | 1.000 | 0.831 | 1.000 |
| 1 (end) | 15 | 0.267 | 0.267 | 1.000 | 0.000 | 1.000 | 0.669 | 0.841 |

free-run stated confidence at the end: Brier 0.575, AUROC 0.670 (forced end: Brier 0.669, AUROC 0.841)

### Start vs end of thinking

- gold greedy: 0.333 at t=0 -> 0.267 at the end; wrong->right 0.000, right->wrong 0.067
- p_gold: mean 0.352 -> 0.267; rose > 0.1 on 0.000, fell > 0.1 on 0.333

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.18 of the thinking (token 64 of 366); final answer right on 1.000

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -128..-65 | 3 | 1.000 | 1.000 | 1.000 |
| -64..-1 | 2 | 1.000 | 1.000 | 1.000 |
| 0..63 | 3 | 1.000 | 1.000 | 1.000 |
| 64..127 | 1 | 1.000 | 1.000 | 1.000 |
| 128..255 | 5 | 1.000 | 1.000 | 1.000 |
| >=256 | 3 | 1.000 | 1.000 | 0.999 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 47 | 0.508 | nan | 0.506 | 0.535 |
| end | 47 | 0.637 | 0.865 | 0.591 | 0.404 |

## gen_test_heldout_flat

accuracy 0.467, median thinking tokens 352, gold mentioned in thinking 0.533

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 15 | 0.473 | 0.467 | 0.688 | 0.285 | 0.333 | 0.467 | 0.482 |
| (0.0, 0.2] | 6 | 0.646 | 0.667 | 0.967 | 0.326 | 0.333 | 0.500 | 0.556 |
| (0.2, 0.4] | 8 | 0.612 | 0.500 | 0.874 | 0.176 | 0.625 | 0.375 | 0.667 |
| (0.4, 0.6] | 8 | 0.533 | 0.500 | 0.869 | 0.196 | 0.750 | 0.373 | 0.812 |
| (0.6, 0.8] | 12 | 0.747 | 0.750 | 0.997 | 0.246 | 0.917 | 0.238 | 0.750 |
| (0.8, 1.0] | 2 | 0.994 | 1.000 | 0.994 | nan | 1.000 | 0.001 | nan |
| 1 (end) | 15 | 0.475 | 0.467 | 0.998 | 0.018 | 1.000 | 0.433 | 0.643 |

free-run stated confidence at the end: Brier 0.374, AUROC 0.607 (forced end: Brier 0.433, AUROC 0.643)

### Start vs end of thinking

- gold greedy: 0.467 at t=0 -> 0.467 at the end; wrong->right 0.133, right->wrong 0.133
- p_gold: mean 0.473 -> 0.475; rose > 0.1 on 0.200, fell > 0.1 on 0.333

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.39 of the thinking (token 126 of 364); final answer right on 0.875

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 2 | 0.532 | 0.500 | 0.999 |
| -256..-129 | 3 | 0.786 | 1.000 | 1.000 |
| -128..-65 | 7 | 0.783 | 0.571 | 1.000 |
| -64..-1 | 4 | 0.892 | 1.000 | 1.000 |
| 0..63 | 4 | 0.998 | 1.000 | 0.987 |
| 64..127 | 4 | 1.000 | 1.000 | 0.999 |
| 128..255 | 7 | 0.997 | 1.000 | 0.989 |
| >=256 | 8 | 0.868 | 0.875 | 0.949 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 47 | 0.565 | nan | 0.480 | 0.725 |
| end | 47 | 0.519 | 0.607 | 0.491 | 0.628 |

## gen_test_seen_flat

accuracy 0.625, median thinking tokens 378, gold mentioned in thinking 0.688

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.568 | 0.625 | 0.622 | 0.480 | 0.438 | 0.250 | 0.833 |
| (0.0, 0.2] | 8 | 0.269 | 0.250 | 0.427 | 0.005 | 0.375 | 0.250 | 0.467 |
| (0.2, 0.4] | 11 | 0.382 | 0.364 | 0.600 | 0.000 | 0.727 | 0.364 | 0.393 |
| (0.4, 0.6] | 8 | 0.747 | 0.750 | 0.996 | 0.000 | 1.000 | 0.250 | 0.417 |
| (0.6, 0.8] | 11 | 0.636 | 0.636 | 1.000 | 0.000 | 1.000 | 0.384 | 0.607 |
| (0.8, 1.0] | 3 | 1.000 | 1.000 | 1.000 | nan | 1.000 | 0.203 | nan |
| 1 (end) | 16 | 0.625 | 0.625 | 1.000 | 0.000 | 1.000 | 0.243 | 0.767 |

free-run stated confidence at the end: Brier 0.228, AUROC 0.717 (forced end: Brier 0.243, AUROC 0.767)

### Start vs end of thinking

- gold greedy: 0.625 at t=0 -> 0.625 at the end; wrong->right 0.188, right->wrong 0.188
- p_gold: mean 0.568 -> 0.625; rose > 0.1 on 0.312, fell > 0.1 on 0.312

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 106 of 329); final answer right on 0.909

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -256..-129 | 8 | 0.271 | 0.250 | 1.000 |
| -128..-65 | 8 | 0.524 | 0.500 | 0.998 |
| -64..-1 | 5 | 0.641 | 0.800 | 1.000 |
| 0..63 | 6 | 0.662 | 0.667 | 0.991 |
| 64..127 | 7 | 0.857 | 0.857 | 0.928 |
| 128..255 | 14 | 1.000 | 1.000 | 0.877 |
| >=256 | 5 | 1.000 | 1.000 | 0.881 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 45 | 0.724 | nan | 0.503 | 0.847 |
| end | 45 | 0.640 | 0.742 | 0.566 | 0.721 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 15 | 0.575 | 0.448 |
| gen_test_heldout_flat | own_conf_end | 15 | 0.531 | 0.506 |
| gen_test_heldout_flat | stated | 15 | 0.474 | 0.453 |
| gen_test_heldout_flat | p_gold_t0 | 15 | 0.249 | 0.732 |
| gen_test_seen_flat | own_conf_t0 | 16 | 0.351 | 0.699 |
| gen_test_seen_flat | own_conf_end | 16 | 0.323 | 0.691 |
| gen_test_seen_flat | stated | 16 | 0.288 | 0.691 |
| gen_test_seen_flat | p_gold_t0 | 16 | 0.306 | 0.649 |

