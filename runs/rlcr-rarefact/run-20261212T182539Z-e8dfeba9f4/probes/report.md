# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T182539Z-e8dfeba9f4/probes/probes.parquet

3715 rollouts, 17165 cuts, 162651 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.462, median thinking tokens 333, gold mentioned in thinking 0.536

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 3715 | 0.480 | 0.502 | 0.690 | 0.299 | 0.341 | 0.483 | 0.677 |
| (0.0, 0.2] | 1637 | 0.415 | 0.436 | 0.725 | 0.246 | 0.312 | 0.476 | 0.637 |
| (0.2, 0.4] | 2509 | 0.401 | 0.407 | 0.825 | 0.141 | 0.542 | 0.426 | 0.677 |
| (0.4, 0.6] | 2264 | 0.374 | 0.377 | 0.906 | 0.057 | 0.792 | 0.381 | 0.669 |
| (0.6, 0.8] | 2183 | 0.376 | 0.375 | 0.937 | 0.036 | 0.904 | 0.350 | 0.678 |
| (0.8, 1.0] | 1142 | 0.347 | 0.343 | 0.938 | 0.024 | 0.940 | 0.309 | 0.676 |
| 1 (end) | 3715 | 0.453 | 0.452 | 0.973 | 0.007 | 0.994 | 0.339 | 0.706 |

free-run stated confidence at the end: Brier 0.213, AUROC 0.712 (forced end: Brier 0.339, AUROC 0.706)

### Start vs end of thinking

- gold greedy: 0.502 at t=0 -> 0.452 at the end; wrong->right 0.119, right->wrong 0.169
- p_gold: mean 0.480 -> 0.453; rose > 0.1 on 0.231, fell > 0.1 on 0.324

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 97 of 315); final answer right on 0.846

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 359 | 0.503 | 0.532 | 0.700 |
| -256..-129 | 819 | 0.555 | 0.589 | 0.863 |
| -128..-65 | 1305 | 0.646 | 0.667 | 0.927 |
| -64..-1 | 1270 | 0.695 | 0.719 | 0.918 |
| 0..63 | 860 | 0.800 | 0.806 | 0.813 |
| 64..127 | 1013 | 0.826 | 0.827 | 0.827 |
| 128..255 | 1892 | 0.846 | 0.847 | 0.824 |
| >=256 | 1022 | 0.743 | 0.750 | 0.688 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 11445 | 0.584 | nan | 0.542 | 0.728 |
| end | 11445 | 0.592 | 0.673 | 0.552 | 0.630 |

## gen_dev

accuracy 0.433, median thinking tokens 336, gold mentioned in thinking 0.491

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 499 | 0.468 | 0.477 | 0.817 | 0.202 | 0.398 | 0.518 | 0.735 |
| (0.0, 0.2] | 208 | 0.372 | 0.404 | 0.791 | 0.207 | 0.356 | 0.544 | 0.759 |
| (0.2, 0.4] | 319 | 0.348 | 0.354 | 0.913 | 0.097 | 0.525 | 0.499 | 0.749 |
| (0.4, 0.6] | 303 | 0.329 | 0.330 | 0.965 | 0.029 | 0.834 | 0.394 | 0.789 |
| (0.6, 0.8] | 274 | 0.336 | 0.339 | 0.987 | 0.012 | 0.960 | 0.360 | 0.792 |
| (0.8, 1.0] | 134 | 0.284 | 0.284 | 1.000 | 0.011 | 0.993 | 0.299 | 0.841 |
| 1 (end) | 499 | 0.430 | 0.429 | 0.993 | 0.001 | 0.992 | 0.344 | 0.771 |

free-run stated confidence at the end: Brier 0.192, AUROC 0.767 (forced end: Brier 0.344, AUROC 0.771)

### Start vs end of thinking

- gold greedy: 0.477 at t=0 -> 0.429 at the end; wrong->right 0.074, right->wrong 0.122
- p_gold: mean 0.468 -> 0.430; rose > 0.1 on 0.120, fell > 0.1 on 0.232

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 86 of 308); final answer right on 0.882

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 38 | 0.436 | 0.447 | 0.551 |
| -256..-129 | 81 | 0.532 | 0.531 | 0.900 |
| -128..-65 | 150 | 0.734 | 0.727 | 0.974 |
| -64..-1 | 163 | 0.822 | 0.847 | 0.962 |
| 0..63 | 98 | 0.872 | 0.878 | 0.893 |
| 64..127 | 116 | 0.872 | 0.871 | 0.900 |
| 128..255 | 220 | 0.890 | 0.886 | 0.897 |
| >=256 | 106 | 0.887 | 0.887 | 0.879 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 1407 | 0.604 | nan | 0.551 | 0.658 |
| end | 1407 | 0.599 | 0.749 | 0.573 | 0.570 |

## gen_test_heldout_flat

accuracy 0.481, median thinking tokens 321, gold mentioned in thinking 0.561

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1859 | 0.473 | 0.507 | 0.655 | 0.305 | 0.358 | 0.456 | 0.685 |
| (0.0, 0.2] | 743 | 0.407 | 0.419 | 0.701 | 0.234 | 0.363 | 0.435 | 0.604 |
| (0.2, 0.4] | 1257 | 0.417 | 0.422 | 0.803 | 0.163 | 0.557 | 0.401 | 0.674 |
| (0.4, 0.6] | 1098 | 0.394 | 0.394 | 0.899 | 0.077 | 0.788 | 0.378 | 0.645 |
| (0.6, 0.8] | 1067 | 0.390 | 0.392 | 0.937 | 0.054 | 0.878 | 0.345 | 0.661 |
| (0.8, 1.0] | 578 | 0.355 | 0.348 | 0.931 | 0.034 | 0.929 | 0.314 | 0.654 |
| 1 (end) | 1859 | 0.471 | 0.470 | 0.966 | 0.011 | 0.995 | 0.330 | 0.698 |

free-run stated confidence at the end: Brier 0.216, AUROC 0.709 (forced end: Brier 0.330, AUROC 0.698)

### Start vs end of thinking

- gold greedy: 0.507 at t=0 -> 0.470 at the end; wrong->right 0.134, right->wrong 0.171
- p_gold: mean 0.473 -> 0.471; rose > 0.1 on 0.261, fell > 0.1 on 0.312

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 94 of 301); final answer right on 0.839

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 220 | 0.531 | 0.564 | 0.647 |
| -256..-129 | 433 | 0.559 | 0.605 | 0.819 |
| -128..-65 | 663 | 0.630 | 0.661 | 0.903 |
| -64..-1 | 661 | 0.651 | 0.681 | 0.909 |
| 0..63 | 449 | 0.791 | 0.800 | 0.785 |
| 64..127 | 514 | 0.815 | 0.817 | 0.812 |
| 128..255 | 970 | 0.845 | 0.847 | 0.808 |
| >=256 | 508 | 0.738 | 0.742 | 0.655 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5745 | 0.592 | nan | 0.550 | 0.732 |
| end | 5745 | 0.600 | 0.661 | 0.566 | 0.655 |

## gen_test_seen_flat

accuracy 0.445, median thinking tokens 350, gold mentioned in thinking 0.519

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1357 | 0.492 | 0.506 | 0.697 | 0.328 | 0.296 | 0.506 | 0.645 |
| (0.0, 0.2] | 686 | 0.436 | 0.464 | 0.736 | 0.272 | 0.242 | 0.500 | 0.665 |
| (0.2, 0.4] | 933 | 0.397 | 0.404 | 0.831 | 0.130 | 0.528 | 0.436 | 0.673 |
| (0.4, 0.6] | 863 | 0.364 | 0.372 | 0.896 | 0.043 | 0.783 | 0.381 | 0.675 |
| (0.6, 0.8] | 842 | 0.371 | 0.365 | 0.922 | 0.020 | 0.919 | 0.353 | 0.680 |
| (0.8, 1.0] | 430 | 0.355 | 0.356 | 0.933 | 0.015 | 0.937 | 0.304 | 0.680 |
| 1 (end) | 1357 | 0.437 | 0.438 | 0.977 | 0.004 | 0.995 | 0.349 | 0.699 |

free-run stated confidence at the end: Brier 0.216, AUROC 0.697 (forced end: Brier 0.349, AUROC 0.699)

### Start vs end of thinking

- gold greedy: 0.506 at t=0 -> 0.438 at the end; wrong->right 0.114, right->wrong 0.182
- p_gold: mean 0.492 -> 0.437; rose > 0.1 on 0.229, fell > 0.1 on 0.375

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 102 of 335); final answer right on 0.845

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 101 | 0.468 | 0.495 | 0.871 |
| -256..-129 | 305 | 0.555 | 0.580 | 0.916 |
| -128..-65 | 492 | 0.642 | 0.657 | 0.943 |
| -64..-1 | 446 | 0.715 | 0.729 | 0.916 |
| 0..63 | 313 | 0.789 | 0.792 | 0.827 |
| 64..127 | 383 | 0.827 | 0.828 | 0.825 |
| 128..255 | 702 | 0.834 | 0.835 | 0.824 |
| >=256 | 408 | 0.712 | 0.723 | 0.679 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4293 | 0.564 | nan | 0.526 | 0.751 |
| end | 4293 | 0.578 | 0.667 | 0.538 | 0.630 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 1857 | 0.481 | 0.590 |
| gen_test_heldout_flat | own_conf_end | 1857 | 0.369 | 0.598 |
| gen_test_heldout_flat | stated | 1858 | 0.263 | 0.603 |
| gen_test_heldout_flat | p_gold_t0 | 1859 | 0.248 | 0.729 |
| gen_test_seen_flat | own_conf_t0 | 1357 | 0.478 | 0.599 |
| gen_test_seen_flat | own_conf_end | 1357 | 0.348 | 0.622 |
| gen_test_seen_flat | stated | 1357 | 0.251 | 0.624 |
| gen_test_seen_flat | p_gold_t0 | 1357 | 0.228 | 0.756 |

