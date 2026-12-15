# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261215T103544Z-53a1d28573/probes/probes.parquet

48 rollouts, 276 cuts, 2447 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.479, median thinking tokens 364, gold mentioned in thinking 0.479

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 48 | 0.449 | 0.438 | 0.726 | 0.193 | 0.417 | 0.491 | 0.621 |
| (0.0, 0.2] | 30 | 0.314 | 0.367 | 0.600 | 0.191 | 0.333 | 0.467 | 0.598 |
| (0.2, 0.4] | 42 | 0.429 | 0.405 | 0.798 | 0.093 | 0.667 | 0.416 | 0.550 |
| (0.4, 0.6] | 45 | 0.310 | 0.311 | 0.783 | 0.023 | 0.778 | 0.441 | 0.527 |
| (0.6, 0.8] | 35 | 0.348 | 0.343 | 0.854 | 0.010 | 0.714 | 0.343 | 0.643 |
| (0.8, 1.0] | 28 | 0.324 | 0.321 | 0.904 | 0.002 | 0.893 | 0.394 | 0.617 |
| 1 (end) | 48 | 0.471 | 0.479 | 0.982 | 0.002 | 1.000 | 0.337 | 0.670 |

free-run stated confidence at the end: Brier 0.205, AUROC 0.762 (forced end: Brier 0.337, AUROC 0.670)

### Start vs end of thinking

- gold greedy: 0.438 at t=0 -> 0.479 at the end; wrong->right 0.125, right->wrong 0.083
- p_gold: mean 0.449 -> 0.471; rose > 0.1 on 0.208, fell > 0.1 on 0.271

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.28 of the thinking (token 88 of 325); final answer right on 0.957

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 4 | 0.674 | 0.500 | 0.829 |
| -256..-129 | 10 | 0.512 | 0.500 | 0.766 |
| -128..-65 | 18 | 0.697 | 0.778 | 0.861 |
| -64..-1 | 11 | 0.684 | 0.636 | 0.843 |
| 0..63 | 12 | 0.930 | 1.000 | 0.743 |
| 64..127 | 10 | 0.803 | 0.800 | 0.619 |
| 128..255 | 25 | 0.950 | 0.960 | 0.803 |
| >=256 | 25 | 0.837 | 0.840 | 0.659 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 145 | 0.585 | nan | 0.484 | 0.681 |
| end | 145 | 0.569 | 0.736 | 0.521 | 0.597 |

## gen_dev

accuracy 0.250, median thinking tokens 362, gold mentioned in thinking 0.250

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.326 | 0.312 | 1.000 | 0.101 | 0.438 | 0.734 | 0.792 |
| (0.0, 0.2] | 13 | 0.219 | 0.308 | 1.000 | 0.154 | 0.462 | 0.457 | 1.000 |
| (0.2, 0.4] | 18 | 0.327 | 0.333 | 1.000 | 0.068 | 0.611 | 0.401 | 0.846 |
| (0.4, 0.6] | 17 | 0.118 | 0.118 | 1.000 | 0.000 | 0.706 | 0.382 | 0.833 |
| (0.6, 0.8] | 15 | 0.133 | 0.133 | 1.000 | 0.000 | 0.467 | 0.250 | 0.885 |
| (0.8, 1.0] | 9 | 0.111 | 0.111 | 1.000 | 0.000 | 0.778 | 0.197 | 1.000 |
| 1 (end) | 16 | 0.250 | 0.250 | 1.000 | 0.000 | 1.000 | 0.435 | 0.688 |

free-run stated confidence at the end: Brier 0.189, AUROC 0.771 (forced end: Brier 0.435, AUROC 0.688)

### Start vs end of thinking

- gold greedy: 0.312 at t=0 -> 0.250 at the end; wrong->right 0.000, right->wrong 0.062
- p_gold: mean 0.326 -> 0.250; rose > 0.1 on 0.000, fell > 0.1 on 0.312

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.20 of the thinking (token 64 of 308); final answer right on 1.000

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -128..-65 | 3 | 1.000 | 1.000 | 0.998 |
| -64..-1 | 2 | 1.000 | 1.000 | 1.000 |
| 0..63 | 3 | 1.000 | 1.000 | 0.995 |
| 64..127 | 2 | 1.000 | 1.000 | 0.960 |
| 128..255 | 5 | 1.000 | 1.000 | 0.940 |
| >=256 | 4 | 1.000 | 1.000 | 0.972 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 51 | 0.584 | nan | 0.543 | 0.512 |
| end | 51 | 0.504 | 0.731 | 0.519 | 0.445 |

## gen_test_heldout_flat

accuracy 0.562, median thinking tokens 442, gold mentioned in thinking 0.562

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.458 | 0.438 | 0.627 | 0.240 | 0.375 | 0.430 | 0.397 |
| (0.0, 0.2] | 8 | 0.545 | 0.625 | 0.812 | 0.278 | 0.125 | 0.468 | 0.250 |
| (0.2, 0.4] | 16 | 0.616 | 0.562 | 0.810 | 0.190 | 0.750 | 0.381 | 0.345 |
| (0.4, 0.6] | 16 | 0.425 | 0.438 | 0.715 | 0.053 | 0.875 | 0.511 | 0.317 |
| (0.6, 0.8] | 14 | 0.526 | 0.500 | 0.794 | 0.044 | 0.857 | 0.452 | 0.489 |
| (0.8, 1.0] | 14 | 0.436 | 0.429 | 0.868 | 0.004 | 0.929 | 0.437 | 0.510 |
| 1 (end) | 16 | 0.539 | 0.562 | 0.953 | 0.006 | 1.000 | 0.384 | 0.524 |

free-run stated confidence at the end: Brier 0.254, AUROC 0.675 (forced end: Brier 0.384, AUROC 0.524)

### Start vs end of thinking

- gold greedy: 0.438 at t=0 -> 0.562 at the end; wrong->right 0.188, right->wrong 0.062
- p_gold: mean 0.458 -> 0.539; rose > 0.1 on 0.312, fell > 0.1 on 0.250

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.42 of the thinking (token 143 of 325); final answer right on 0.889

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 4 | 0.674 | 0.500 | 0.829 |
| -256..-129 | 7 | 0.571 | 0.571 | 0.792 |
| -128..-65 | 7 | 0.566 | 0.714 | 0.764 |
| -64..-1 | 4 | 0.929 | 1.000 | 0.725 |
| 0..63 | 5 | 0.836 | 1.000 | 0.508 |
| 64..127 | 6 | 0.865 | 0.833 | 0.486 |
| 128..255 | 9 | 0.909 | 0.889 | 0.662 |
| >=256 | 15 | 0.729 | 0.733 | 0.517 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 49 | 0.544 | nan | 0.479 | 0.720 |
| end | 49 | 0.513 | 0.650 | 0.494 | 0.652 |

## gen_test_seen_flat

accuracy 0.625, median thinking tokens 354, gold mentioned in thinking 0.625

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 16 | 0.563 | 0.562 | 0.707 | 0.323 | 0.438 | 0.309 | 0.667 |
| (0.0, 0.2] | 9 | 0.245 | 0.222 | 0.287 | 0.211 | 0.333 | 0.479 | 0.500 |
| (0.2, 0.4] | 8 | 0.282 | 0.250 | 0.512 | 0.052 | 0.625 | 0.519 | 0.312 |
| (0.4, 0.6] | 12 | 0.429 | 0.417 | 0.813 | 0.046 | 0.750 | 0.432 | 0.472 |
| (0.6, 0.8] | 6 | 0.469 | 0.500 | 0.939 | 0.000 | 1.000 | 0.320 | 0.667 |
| (0.8, 1.0] | 5 | 0.392 | 0.400 | 0.981 | 0.000 | 1.000 | 0.631 | 0.500 |
| 1 (end) | 16 | 0.625 | 0.625 | 1.000 | 0.000 | 1.000 | 0.192 | 0.867 |

free-run stated confidence at the end: Brier 0.172, AUROC 0.917 (forced end: Brier 0.192, AUROC 0.867)

### Start vs end of thinking

- gold greedy: 0.562 at t=0 -> 0.625 at the end; wrong->right 0.188, right->wrong 0.125
- p_gold: mean 0.563 -> 0.625; rose > 0.1 on 0.312, fell > 0.1 on 0.250

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.27 of the thinking (token 82 of 336); final answer right on 1.000

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| -256..-129 | 3 | 0.376 | 0.333 | 0.706 |
| -128..-65 | 8 | 0.697 | 0.750 | 0.896 |
| -64..-1 | 5 | 0.361 | 0.200 | 0.875 |
| 0..63 | 4 | 0.996 | 1.000 | 0.849 |
| 64..127 | 2 | 0.420 | 0.500 | 0.675 |
| 128..255 | 11 | 0.962 | 1.000 | 0.856 |
| >=256 | 6 | 1.000 | 1.000 | 0.805 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 45 | 0.634 | nan | 0.538 | 0.821 |
| end | 45 | 0.688 | 0.878 | 0.550 | 0.733 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 16 | 0.565 | 0.467 |
| gen_test_heldout_flat | own_conf_end | 16 | 0.396 | 0.508 |
| gen_test_heldout_flat | stated | 16 | 0.239 | 0.622 |
| gen_test_heldout_flat | p_gold_t0 | 16 | 0.232 | 0.743 |
| gen_test_seen_flat | own_conf_t0 | 16 | 0.331 | 0.670 |
| gen_test_seen_flat | own_conf_end | 16 | 0.235 | 0.760 |
| gen_test_seen_flat | stated | 16 | 0.237 | 0.720 |
| gen_test_seen_flat | p_gold_t0 | 16 | 0.297 | 0.655 |

