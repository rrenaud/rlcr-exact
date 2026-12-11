# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261211T042721Z-d7930da3c8/probes/probes.parquet

24 rollouts, 130 cuts, 1126 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.292, median thinking tokens 378, gold mentioned in thinking 0.375

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 24 | 0.325 | 0.375 | 0.612 | 0.207 | 0.458 | 0.625 | 0.773 |
| (0.0, 0.2] | 13 | 0.005 | 0.000 | 0.000 | 0.006 | 0.000 | 0.844 | 1.000 |
| (0.2, 0.4] | 19 | 0.012 | 0.000 | 0.005 | 0.015 | 0.053 | 0.672 | 0.910 |
| (0.4, 0.6] | 21 | 0.108 | 0.143 | 0.341 | 0.053 | 0.238 | 0.698 | 0.824 |
| (0.6, 0.8] | 19 | 0.101 | 0.105 | 0.271 | 0.040 | 0.368 | 0.548 | 0.886 |
| (0.8, 1.0] | 10 | 0.008 | 0.000 | 0.060 | 0.003 | 0.700 | 0.620 | 0.778 |
| 1 (end) | 24 | 0.248 | 0.250 | 0.818 | 0.013 | 0.917 | 0.497 | 0.916 |

free-run stated confidence at the end: Brier 0.397, AUROC 0.874 (forced end: Brier 0.497, AUROC 0.916)

### Start vs end of thinking

- gold greedy: 0.375 at t=0 -> 0.250 at the end; wrong->right 0.083, right->wrong 0.208
- p_gold: mean 0.325 -> 0.248; rose > 0.1 on 0.167, fell > 0.1 on 0.458

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 110 of 314); final answer right on 0.778

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 3 | 0.098 | 0.000 | 0.997 |
| -256..-129 | 2 | 0.457 | 0.500 | 0.999 |
| -128..-65 | 3 | 0.420 | 0.333 | 1.000 |
| -64..-1 | 6 | 0.367 | 0.500 | 1.000 |
| 0..63 | 3 | 0.005 | 0.000 | 1.000 |
| 64..127 | 8 | 0.312 | 0.375 | 0.959 |
| 128..255 | 8 | 0.621 | 0.625 | 0.998 |
| >=256 | 4 | 0.260 | 0.250 | 0.999 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 80 | 0.582 | nan | 0.532 | 0.664 |
| end | 80 | 0.670 | 0.855 | 0.669 | 0.493 |

## dev

accuracy 0.125, median thinking tokens 382, gold mentioned in thinking 0.125

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 8 | 0.258 | 0.250 | 1.000 | 0.152 | 0.625 | 0.875 | 0.857 |
| (0.0, 0.2] | 5 | 0.006 | 0.000 | nan | 0.006 | 0.000 | 0.997 | nan |
| (0.2, 0.4] | 9 | 0.009 | 0.000 | 0.014 | 0.009 | 0.000 | 0.863 | 1.000 |
| (0.4, 0.6] | 9 | 0.019 | 0.000 | 0.119 | 0.007 | 0.111 | 0.754 | 1.000 |
| (0.6, 0.8] | 8 | 0.028 | 0.000 | 0.223 | 0.000 | 0.250 | 0.581 | 1.000 |
| (0.8, 1.0] | 6 | 0.000 | 0.000 | nan | 0.000 | 0.667 | 0.590 | nan |
| 1 (end) | 8 | 0.113 | 0.125 | 0.905 | 0.000 | 1.000 | 0.685 | 1.000 |

free-run stated confidence at the end: Brier 0.536, AUROC 0.786 (forced end: Brier 0.685, AUROC 1.000)

### Start vs end of thinking

- gold greedy: 0.250 at t=0 -> 0.125 at the end; wrong->right 0.000, right->wrong 0.125
- p_gold: mean 0.258 -> 0.113; rose > 0.1 on 0.000, fell > 0.1 on 0.500

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.17 of the thinking (token 54 of 314); final answer right on 1.000

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -64..-1 | 1 | 1.000 | 1.000 | 1.000 |
| 0..63 | 1 | 0.014 | 0.000 | 1.000 |
| 64..127 | 1 | 0.119 | 0.000 | 1.000 |
| 128..255 | 1 | 0.223 | 0.000 | 1.000 |
| >=256 | 1 | 0.905 | 1.000 | 1.000 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 27 | 0.592 | nan | 0.635 | 0.428 |
| end | 27 | 0.691 | 1.000 | 0.569 | 0.336 |

## test_heldout_flat

accuracy 0.375, median thinking tokens 362, gold mentioned in thinking 0.500

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 8 | 0.346 | 0.375 | 0.699 | 0.134 | 0.375 | 0.500 | 0.733 |
| (0.0, 0.2] | 4 | 0.010 | 0.000 | 0.000 | 0.014 | 0.000 | 0.746 | 1.000 |
| (0.2, 0.4] | 5 | 0.026 | 0.000 | 0.004 | 0.110 | 0.000 | 0.199 | 1.000 |
| (0.4, 0.6] | 7 | 0.201 | 0.286 | 0.284 | 0.168 | 0.143 | 0.566 | 0.600 |
| (0.6, 0.8] | 6 | 0.160 | 0.167 | 0.133 | 0.187 | 0.333 | 0.327 | 0.778 |
| (0.8, 1.0] | 2 | 0.042 | 0.000 | 0.060 | 0.023 | 0.500 | 0.495 | 1.000 |
| 1 (end) | 8 | 0.269 | 0.250 | 0.645 | 0.044 | 0.875 | 0.413 | 0.867 |

free-run stated confidence at the end: Brier 0.376, AUROC 0.933 (forced end: Brier 0.413, AUROC 0.867)

### Start vs end of thinking

- gold greedy: 0.375 at t=0 -> 0.250 at the end; wrong->right 0.125, right->wrong 0.250
- p_gold: mean 0.346 -> 0.269; rose > 0.1 on 0.125, fell > 0.1 on 0.375

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.39 of the thinking (token 135 of 416); final answer right on 0.750

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 2 | 0.067 | 0.000 | 0.996 |
| -256..-129 | 2 | 0.457 | 0.500 | 0.999 |
| -128..-65 | 3 | 0.420 | 0.333 | 1.000 |
| -64..-1 | 2 | 0.007 | 0.000 | 1.000 |
| 0..63 | 1 | 0.001 | 0.000 | 1.000 |
| 64..127 | 4 | 0.178 | 0.250 | 0.947 |
| 128..255 | 4 | 0.529 | 0.500 | 0.995 |
| >=256 | 3 | 0.046 | 0.000 | 0.999 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 26 | 0.556 | nan | 0.525 | 0.743 |
| end | 26 | 0.660 | 0.833 | 0.817 | 0.611 |

## test_seen_flat

accuracy 0.375, median thinking tokens 370, gold mentioned in thinking 0.500

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 8 | 0.370 | 0.500 | 0.397 | 0.355 | 0.375 | 0.500 | 0.867 |
| (0.0, 0.2] | 4 | 0.000 | 0.000 | nan | 0.000 | 0.000 | 0.750 | nan |
| (0.2, 0.4] | 5 | 0.003 | 0.000 | 0.000 | 0.003 | 0.200 | 0.799 | 0.750 |
| (0.4, 0.6] | 5 | 0.136 | 0.200 | 0.679 | 0.000 | 0.600 | 0.783 | 1.000 |
| (0.6, 0.8] | 5 | 0.146 | 0.200 | 0.731 | 0.000 | 0.600 | 0.761 | 1.000 |
| (0.8, 1.0] | 2 | 0.000 | 0.000 | nan | 0.000 | 1.000 | 0.834 | nan |
| 1 (end) | 8 | 0.361 | 0.375 | 0.962 | 0.001 | 0.875 | 0.393 | 0.933 |

free-run stated confidence at the end: Brier 0.280, AUROC 0.900 (forced end: Brier 0.393, AUROC 0.933)

### Start vs end of thinking

- gold greedy: 0.500 at t=0 -> 0.375 at the end; wrong->right 0.125, right->wrong 0.250
- p_gold: mean 0.370 -> 0.361; rose > 0.1 on 0.375, fell > 0.1 on 0.500

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.27 of the thinking (token 56 of 240); final answer right on 0.750

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 1 | 0.160 | 0.000 | 1.000 |
| -64..-1 | 3 | 0.397 | 0.667 | 1.000 |
| 0..63 | 1 | 0.000 | 0.000 | 1.000 |
| 64..127 | 3 | 0.554 | 0.667 | 0.960 |
| 128..255 | 3 | 0.878 | 1.000 | 1.000 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 27 | 0.618 | nan | 0.537 | 0.816 |
| end | 27 | 0.678 | 0.875 | 0.500 | 0.553 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| test_heldout_flat | own_conf_t0 | 8 | 0.672 | 0.428 |
| test_heldout_flat | own_conf_end | 8 | 0.594 | 0.593 |
| test_heldout_flat | stated | 8 | 0.542 | 0.555 |
| test_heldout_flat | p_gold_t0 | 8 | 0.202 | 0.801 |
| test_seen_flat | own_conf_t0 | 8 | 0.437 | 0.652 |
| test_seen_flat | own_conf_end | 8 | 0.355 | 0.766 |
| test_seen_flat | stated | 8 | 0.343 | 0.721 |
| test_seen_flat | p_gold_t0 | 8 | 0.330 | 0.504 |

