# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261215T151241Z-8c0c69ca70/probes/probes.parquet

3714 rollouts, 16818 cuts, 158055 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.453, median thinking tokens 331, gold mentioned in thinking 0.529

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 3714 | 0.480 | 0.506 | 0.688 | 0.307 | 0.336 | 0.486 | 0.677 |
| (0.0, 0.2] | 1544 | 0.407 | 0.422 | 0.730 | 0.244 | 0.310 | 0.526 | 0.682 |
| (0.2, 0.4] | 2403 | 0.386 | 0.387 | 0.817 | 0.152 | 0.511 | 0.491 | 0.678 |
| (0.4, 0.6] | 2194 | 0.367 | 0.368 | 0.903 | 0.086 | 0.753 | 0.439 | 0.689 |
| (0.6, 0.8] | 2128 | 0.362 | 0.362 | 0.952 | 0.049 | 0.866 | 0.401 | 0.706 |
| (0.8, 1.0] | 1121 | 0.321 | 0.320 | 0.957 | 0.028 | 0.933 | 0.337 | 0.719 |
| 1 (end) | 3714 | 0.445 | 0.444 | 0.973 | 0.008 | 0.993 | 0.361 | 0.707 |

free-run stated confidence at the end: Brier 0.294, AUROC 0.684 (forced end: Brier 0.361, AUROC 0.707)

### Start vs end of thinking

- gold greedy: 0.506 at t=0 -> 0.444 at the end; wrong->right 0.119, right->wrong 0.181
- p_gold: mean 0.480 -> 0.445; rose > 0.1 on 0.225, fell > 0.1 on 0.327

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 96 of 311); final answer right on 0.841

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 312 | 0.494 | 0.561 | 0.740 |
| -256..-129 | 802 | 0.569 | 0.595 | 0.915 |
| -128..-65 | 1291 | 0.657 | 0.683 | 0.956 |
| -64..-1 | 1171 | 0.689 | 0.709 | 0.953 |
| 0..63 | 778 | 0.795 | 0.794 | 0.871 |
| 64..127 | 942 | 0.833 | 0.834 | 0.887 |
| 128..255 | 1832 | 0.843 | 0.844 | 0.866 |
| >=256 | 997 | 0.697 | 0.697 | 0.730 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 11470 | 0.596 | nan | 0.556 | 0.730 |
| end | 11470 | 0.575 | 0.671 | 0.562 | 0.630 |

## gen_dev

accuracy 0.430, median thinking tokens 332, gold mentioned in thinking 0.482

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 500 | 0.471 | 0.480 | 0.820 | 0.207 | 0.395 | 0.513 | 0.692 |
| (0.0, 0.2] | 209 | 0.332 | 0.354 | 0.773 | 0.125 | 0.354 | 0.556 | 0.740 |
| (0.2, 0.4] | 319 | 0.342 | 0.323 | 0.882 | 0.091 | 0.550 | 0.567 | 0.681 |
| (0.4, 0.6] | 276 | 0.345 | 0.337 | 0.949 | 0.057 | 0.745 | 0.469 | 0.730 |
| (0.6, 0.8] | 268 | 0.311 | 0.306 | 0.966 | 0.032 | 0.854 | 0.421 | 0.765 |
| (0.8, 1.0] | 133 | 0.289 | 0.286 | 0.978 | 0.013 | 0.940 | 0.354 | 0.750 |
| 1 (end) | 500 | 0.432 | 0.432 | 0.993 | 0.008 | 0.996 | 0.374 | 0.746 |

free-run stated confidence at the end: Brier 0.311, AUROC 0.708 (forced end: Brier 0.374, AUROC 0.746)

### Start vs end of thinking

- gold greedy: 0.480 at t=0 -> 0.432 at the end; wrong->right 0.064, right->wrong 0.112
- p_gold: mean 0.471 -> 0.432; rose > 0.1 on 0.112, fell > 0.1 on 0.226

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 91 of 310); final answer right on 0.888

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 23 | 0.479 | 0.522 | 0.827 |
| -256..-129 | 79 | 0.638 | 0.658 | 0.920 |
| -128..-65 | 160 | 0.732 | 0.738 | 0.966 |
| -64..-1 | 146 | 0.832 | 0.836 | 0.964 |
| 0..63 | 92 | 0.859 | 0.870 | 0.909 |
| 64..127 | 110 | 0.910 | 0.909 | 0.938 |
| 128..255 | 227 | 0.913 | 0.916 | 0.899 |
| >=256 | 94 | 0.892 | 0.894 | 0.828 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 1411 | 0.586 | nan | 0.551 | 0.661 |
| end | 1411 | 0.598 | 0.735 | 0.585 | 0.578 |

## gen_test_heldout_flat

accuracy 0.471, median thinking tokens 318, gold mentioned in thinking 0.553

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1858 | 0.475 | 0.505 | 0.661 | 0.309 | 0.347 | 0.461 | 0.705 |
| (0.0, 0.2] | 686 | 0.416 | 0.430 | 0.735 | 0.254 | 0.359 | 0.507 | 0.661 |
| (0.2, 0.4] | 1190 | 0.394 | 0.398 | 0.792 | 0.165 | 0.534 | 0.469 | 0.672 |
| (0.4, 0.6] | 1089 | 0.379 | 0.385 | 0.887 | 0.109 | 0.753 | 0.428 | 0.678 |
| (0.6, 0.8] | 1041 | 0.382 | 0.382 | 0.953 | 0.065 | 0.861 | 0.400 | 0.697 |
| (0.8, 1.0] | 544 | 0.329 | 0.329 | 0.944 | 0.040 | 0.933 | 0.343 | 0.693 |
| 1 (end) | 1858 | 0.460 | 0.457 | 0.965 | 0.010 | 0.992 | 0.348 | 0.704 |

free-run stated confidence at the end: Brier 0.279, AUROC 0.700 (forced end: Brier 0.348, AUROC 0.704)

### Start vs end of thinking

- gold greedy: 0.505 at t=0 -> 0.457 at the end; wrong->right 0.132, right->wrong 0.181
- p_gold: mean 0.475 -> 0.460; rose > 0.1 on 0.250, fell > 0.1 on 0.323

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 93 of 294); final answer right on 0.830

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 182 | 0.515 | 0.582 | 0.686 |
| -256..-129 | 401 | 0.573 | 0.603 | 0.901 |
| -128..-65 | 644 | 0.646 | 0.682 | 0.950 |
| -64..-1 | 610 | 0.648 | 0.672 | 0.951 |
| 0..63 | 406 | 0.770 | 0.766 | 0.866 |
| 64..127 | 477 | 0.813 | 0.816 | 0.877 |
| 128..255 | 933 | 0.834 | 0.832 | 0.866 |
| >=256 | 528 | 0.686 | 0.689 | 0.715 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5758 | 0.613 | nan | 0.562 | 0.734 |
| end | 5758 | 0.573 | 0.660 | 0.565 | 0.651 |

## gen_test_seen_flat

accuracy 0.437, median thinking tokens 344, gold mentioned in thinking 0.513

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1356 | 0.491 | 0.516 | 0.682 | 0.343 | 0.299 | 0.509 | 0.639 |
| (0.0, 0.2] | 649 | 0.422 | 0.436 | 0.711 | 0.272 | 0.243 | 0.536 | 0.695 |
| (0.2, 0.4] | 894 | 0.391 | 0.394 | 0.829 | 0.159 | 0.466 | 0.495 | 0.691 |
| (0.4, 0.6] | 829 | 0.359 | 0.357 | 0.908 | 0.065 | 0.755 | 0.443 | 0.695 |
| (0.6, 0.8] | 819 | 0.355 | 0.355 | 0.948 | 0.033 | 0.877 | 0.395 | 0.703 |
| (0.8, 1.0] | 444 | 0.320 | 0.320 | 0.967 | 0.019 | 0.930 | 0.325 | 0.752 |
| 1 (end) | 1356 | 0.430 | 0.431 | 0.979 | 0.005 | 0.993 | 0.375 | 0.699 |

free-run stated confidence at the end: Brier 0.309, AUROC 0.652 (forced end: Brier 0.375, AUROC 0.699)

### Start vs end of thinking

- gold greedy: 0.516 at t=0 -> 0.431 at the end; wrong->right 0.120, right->wrong 0.206
- p_gold: mean 0.491 -> 0.430; rose > 0.1 on 0.234, fell > 0.1 on 0.369

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.34 of the thinking (token 102 of 333); final answer right on 0.842

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 107 | 0.462 | 0.533 | 0.814 |
| -256..-129 | 322 | 0.546 | 0.568 | 0.932 |
| -128..-65 | 487 | 0.646 | 0.667 | 0.961 |
| -64..-1 | 415 | 0.699 | 0.718 | 0.952 |
| 0..63 | 280 | 0.811 | 0.811 | 0.867 |
| 64..127 | 355 | 0.836 | 0.837 | 0.884 |
| 128..255 | 672 | 0.833 | 0.836 | 0.855 |
| >=256 | 375 | 0.662 | 0.659 | 0.726 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4301 | 0.578 | nan | 0.539 | 0.753 |
| end | 4301 | 0.573 | 0.664 | 0.564 | 0.631 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 1856 | 0.482 | 0.591 |
| gen_test_heldout_flat | own_conf_end | 1856 | 0.388 | 0.595 |
| gen_test_heldout_flat | stated | 1858 | 0.323 | 0.587 |
| gen_test_heldout_flat | p_gold_t0 | 1858 | 0.250 | 0.727 |
| gen_test_seen_flat | own_conf_t0 | 1356 | 0.484 | 0.579 |
| gen_test_seen_flat | own_conf_end | 1356 | 0.375 | 0.621 |
| gen_test_seen_flat | stated | 1356 | 0.313 | 0.601 |
| gen_test_seen_flat | p_gold_t0 | 1356 | 0.228 | 0.756 |

