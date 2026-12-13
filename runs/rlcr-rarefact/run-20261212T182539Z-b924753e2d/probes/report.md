# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T182539Z-b924753e2d/probes/probes.parquet

3716 rollouts, 16213 cuts, 153419 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.462, median thinking tokens 322, gold mentioned in thinking 0.530

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 3716 | 0.484 | 0.503 | 0.697 | 0.302 | 0.343 | 0.496 | 0.654 |
| (0.0, 0.2] | 1432 | 0.414 | 0.422 | 0.732 | 0.235 | 0.307 | 0.499 | 0.647 |
| (0.2, 0.4] | 2365 | 0.402 | 0.403 | 0.830 | 0.146 | 0.530 | 0.439 | 0.667 |
| (0.4, 0.6] | 2073 | 0.374 | 0.377 | 0.911 | 0.068 | 0.792 | 0.372 | 0.682 |
| (0.6, 0.8] | 1967 | 0.380 | 0.383 | 0.952 | 0.036 | 0.900 | 0.333 | 0.695 |
| (0.8, 1.0] | 944 | 0.331 | 0.334 | 0.962 | 0.024 | 0.939 | 0.289 | 0.698 |
| 1 (end) | 3716 | 0.454 | 0.452 | 0.976 | 0.006 | 0.991 | 0.333 | 0.703 |

free-run stated confidence at the end: Brier 0.219, AUROC 0.692 (forced end: Brier 0.333, AUROC 0.703)

### Start vs end of thinking

- gold greedy: 0.503 at t=0 -> 0.452 at the end; wrong->right 0.118, right->wrong 0.169
- p_gold: mean 0.484 -> 0.454; rose > 0.1 on 0.221, fell > 0.1 on 0.308

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 95 of 301); final answer right on 0.853

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 294 | 0.522 | 0.554 | 0.698 |
| -256..-129 | 722 | 0.575 | 0.602 | 0.898 |
| -128..-65 | 1302 | 0.657 | 0.678 | 0.947 |
| -64..-1 | 1211 | 0.705 | 0.723 | 0.940 |
| 0..63 | 780 | 0.797 | 0.796 | 0.836 |
| 64..127 | 949 | 0.830 | 0.831 | 0.839 |
| 128..255 | 1783 | 0.857 | 0.856 | 0.831 |
| >=256 | 855 | 0.764 | 0.760 | 0.701 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 11446 | 0.578 | nan | 0.543 | 0.730 |
| end | 11446 | 0.597 | 0.679 | 0.544 | 0.629 |

## gen_dev

accuracy 0.450, median thinking tokens 330, gold mentioned in thinking 0.500

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 500 | 0.470 | 0.478 | 0.821 | 0.182 | 0.417 | 0.519 | 0.661 |
| (0.0, 0.2] | 186 | 0.359 | 0.360 | 0.791 | 0.121 | 0.398 | 0.551 | 0.662 |
| (0.2, 0.4] | 315 | 0.378 | 0.375 | 0.900 | 0.106 | 0.583 | 0.502 | 0.667 |
| (0.4, 0.6] | 279 | 0.370 | 0.366 | 0.960 | 0.030 | 0.853 | 0.390 | 0.726 |
| (0.6, 0.8] | 266 | 0.357 | 0.357 | 0.966 | 0.018 | 0.895 | 0.341 | 0.700 |
| (0.8, 1.0] | 115 | 0.323 | 0.330 | 0.978 | 0.001 | 0.965 | 0.248 | 0.786 |
| 1 (end) | 500 | 0.446 | 0.446 | 0.990 | 0.001 | 0.990 | 0.339 | 0.726 |

free-run stated confidence at the end: Brier 0.212, AUROC 0.704 (forced end: Brier 0.339, AUROC 0.726)

### Start vs end of thinking

- gold greedy: 0.478 at t=0 -> 0.446 at the end; wrong->right 0.076, right->wrong 0.108
- p_gold: mean 0.470 -> 0.446; rose > 0.1 on 0.118, fell > 0.1 on 0.206

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 89 of 301); final answer right on 0.892

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 29 | 0.464 | 0.414 | 0.769 |
| -256..-129 | 79 | 0.618 | 0.582 | 0.896 |
| -128..-65 | 153 | 0.767 | 0.771 | 0.940 |
| -64..-1 | 152 | 0.855 | 0.862 | 0.968 |
| 0..63 | 97 | 0.872 | 0.876 | 0.866 |
| 64..127 | 117 | 0.893 | 0.897 | 0.868 |
| 128..255 | 223 | 0.920 | 0.915 | 0.859 |
| >=256 | 114 | 0.835 | 0.842 | 0.734 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 1400 | 0.579 | nan | 0.537 | 0.652 |
| end | 1400 | 0.594 | 0.713 | 0.510 | 0.580 |

## gen_test_heldout_flat

accuracy 0.476, median thinking tokens 311, gold mentioned in thinking 0.548

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1858 | 0.478 | 0.504 | 0.665 | 0.309 | 0.357 | 0.477 | 0.684 |
| (0.0, 0.2] | 621 | 0.416 | 0.427 | 0.725 | 0.240 | 0.356 | 0.442 | 0.672 |
| (0.2, 0.4] | 1141 | 0.394 | 0.391 | 0.806 | 0.150 | 0.546 | 0.424 | 0.684 |
| (0.4, 0.6] | 1015 | 0.386 | 0.387 | 0.895 | 0.091 | 0.773 | 0.359 | 0.678 |
| (0.6, 0.8] | 935 | 0.382 | 0.383 | 0.945 | 0.048 | 0.891 | 0.315 | 0.718 |
| (0.8, 1.0] | 474 | 0.343 | 0.346 | 0.967 | 0.040 | 0.924 | 0.272 | 0.714 |
| 1 (end) | 1858 | 0.465 | 0.463 | 0.968 | 0.009 | 0.990 | 0.329 | 0.701 |

free-run stated confidence at the end: Brier 0.217, AUROC 0.702 (forced end: Brier 0.329, AUROC 0.701)

### Start vs end of thinking

- gold greedy: 0.504 at t=0 -> 0.463 at the end; wrong->right 0.129, right->wrong 0.171
- p_gold: mean 0.478 -> 0.465; rose > 0.1 on 0.250, fell > 0.1 on 0.309

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 93 of 290); final answer right on 0.845

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 175 | 0.548 | 0.606 | 0.669 |
| -256..-129 | 356 | 0.582 | 0.635 | 0.871 |
| -128..-65 | 651 | 0.639 | 0.670 | 0.935 |
| -64..-1 | 610 | 0.660 | 0.677 | 0.940 |
| 0..63 | 394 | 0.788 | 0.782 | 0.820 |
| 64..127 | 481 | 0.813 | 0.813 | 0.833 |
| 128..255 | 900 | 0.847 | 0.846 | 0.828 |
| >=256 | 417 | 0.738 | 0.729 | 0.697 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5743 | 0.594 | nan | 0.555 | 0.734 |
| end | 5743 | 0.602 | 0.679 | 0.550 | 0.647 |

## gen_test_seen_flat

accuracy 0.446, median thinking tokens 334, gold mentioned in thinking 0.518

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1358 | 0.497 | 0.510 | 0.697 | 0.336 | 0.296 | 0.514 | 0.613 |
| (0.0, 0.2] | 625 | 0.428 | 0.435 | 0.722 | 0.264 | 0.230 | 0.540 | 0.630 |
| (0.2, 0.4] | 909 | 0.421 | 0.427 | 0.837 | 0.156 | 0.491 | 0.435 | 0.652 |
| (0.4, 0.6] | 779 | 0.359 | 0.367 | 0.914 | 0.052 | 0.796 | 0.382 | 0.676 |
| (0.6, 0.8] | 766 | 0.387 | 0.393 | 0.956 | 0.028 | 0.913 | 0.353 | 0.669 |
| (0.8, 1.0] | 355 | 0.319 | 0.318 | 0.952 | 0.012 | 0.949 | 0.325 | 0.654 |
| 1 (end) | 1358 | 0.440 | 0.440 | 0.981 | 0.004 | 0.993 | 0.334 | 0.699 |

free-run stated confidence at the end: Brier 0.225, AUROC 0.675 (forced end: Brier 0.334, AUROC 0.699)

### Start vs end of thinking

- gold greedy: 0.510 at t=0 -> 0.440 at the end; wrong->right 0.119, right->wrong 0.189
- p_gold: mean 0.497 -> 0.440; rose > 0.1 on 0.219, fell > 0.1 on 0.345

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.34 of the thinking (token 99 of 318); final answer right on 0.851

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 90 | 0.490 | 0.500 | 0.732 |
| -256..-129 | 287 | 0.554 | 0.568 | 0.932 |
| -128..-65 | 498 | 0.646 | 0.661 | 0.965 |
| -64..-1 | 449 | 0.715 | 0.739 | 0.932 |
| 0..63 | 289 | 0.785 | 0.789 | 0.848 |
| 64..127 | 351 | 0.833 | 0.835 | 0.836 |
| 128..255 | 660 | 0.849 | 0.852 | 0.826 |
| >=256 | 324 | 0.773 | 0.772 | 0.693 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4303 | 0.556 | nan | 0.525 | 0.753 |
| end | 4303 | 0.593 | 0.669 | 0.538 | 0.634 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 1857 | 0.487 | 0.585 |
| gen_test_heldout_flat | own_conf_end | 1857 | 0.369 | 0.595 |
| gen_test_heldout_flat | stated | 1858 | 0.262 | 0.595 |
| gen_test_heldout_flat | p_gold_t0 | 1858 | 0.254 | 0.726 |
| gen_test_seen_flat | own_conf_t0 | 1358 | 0.485 | 0.577 |
| gen_test_seen_flat | own_conf_end | 1358 | 0.343 | 0.619 |
| gen_test_seen_flat | stated | 1358 | 0.255 | 0.612 |
| gen_test_seen_flat | p_gold_t0 | 1358 | 0.236 | 0.753 |

