# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261215T151125Z-bb321e24b3/probes/probes.parquet

3715 rollouts, 16651 cuts, 156553 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.469, median thinking tokens 333, gold mentioned in thinking 0.536

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 3715 | 0.481 | 0.509 | 0.689 | 0.297 | 0.347 | 0.326 | 0.731 |
| (0.0, 0.2] | 1564 | 0.425 | 0.442 | 0.739 | 0.237 | 0.325 | 0.237 | 0.730 |
| (0.2, 0.4] | 2367 | 0.409 | 0.411 | 0.829 | 0.139 | 0.546 | 0.227 | 0.742 |
| (0.4, 0.6] | 2166 | 0.387 | 0.388 | 0.924 | 0.061 | 0.802 | 0.213 | 0.744 |
| (0.6, 0.8] | 2085 | 0.399 | 0.401 | 0.955 | 0.035 | 0.906 | 0.215 | 0.743 |
| (0.8, 1.0] | 1039 | 0.346 | 0.348 | 0.962 | 0.027 | 0.941 | 0.208 | 0.729 |
| 1 (end) | 3715 | 0.462 | 0.463 | 0.976 | 0.009 | 0.994 | 0.220 | 0.752 |

free-run stated confidence at the end: Brier 0.204, AUROC 0.748 (forced end: Brier 0.220, AUROC 0.752)

### Start vs end of thinking

- gold greedy: 0.509 at t=0 -> 0.463 at the end; wrong->right 0.120, right->wrong 0.167
- p_gold: mean 0.481 -> 0.462; rose > 0.1 on 0.236, fell > 0.1 on 0.317

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.32 of the thinking (token 97 of 317); final answer right on 0.860

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 275 | 0.436 | 0.458 | 0.482 |
| -256..-129 | 801 | 0.552 | 0.582 | 0.648 |
| -128..-65 | 1304 | 0.655 | 0.683 | 0.746 |
| -64..-1 | 1274 | 0.698 | 0.730 | 0.745 |
| 0..63 | 817 | 0.815 | 0.819 | 0.638 |
| 64..127 | 1001 | 0.864 | 0.869 | 0.666 |
| 128..255 | 1869 | 0.862 | 0.865 | 0.655 |
| >=256 | 940 | 0.797 | 0.798 | 0.593 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 11420 | 0.598 | nan | 0.533 | 0.728 |
| end | 11420 | 0.605 | 0.716 | 0.568 | 0.638 |

## gen_dev

accuracy 0.448, median thinking tokens 332, gold mentioned in thinking 0.502

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 500 | 0.471 | 0.490 | 0.815 | 0.193 | 0.415 | 0.336 | 0.801 |
| (0.0, 0.2] | 207 | 0.386 | 0.401 | 0.830 | 0.139 | 0.379 | 0.215 | 0.816 |
| (0.2, 0.4] | 303 | 0.380 | 0.376 | 0.922 | 0.080 | 0.555 | 0.205 | 0.824 |
| (0.4, 0.6] | 290 | 0.357 | 0.348 | 0.978 | 0.030 | 0.816 | 0.177 | 0.838 |
| (0.6, 0.8] | 264 | 0.396 | 0.398 | 0.990 | 0.016 | 0.958 | 0.170 | 0.851 |
| (0.8, 1.0] | 143 | 0.269 | 0.266 | 0.983 | 0.011 | 0.965 | 0.161 | 0.836 |
| 1 (end) | 500 | 0.448 | 0.448 | 0.991 | 0.007 | 0.994 | 0.185 | 0.828 |

free-run stated confidence at the end: Brier 0.168, AUROC 0.816 (forced end: Brier 0.185, AUROC 0.828)

### Start vs end of thinking

- gold greedy: 0.490 at t=0 -> 0.448 at the end; wrong->right 0.074, right->wrong 0.116
- p_gold: mean 0.471 -> 0.448; rose > 0.1 on 0.124, fell > 0.1 on 0.220

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 90 of 319); final answer right on 0.888

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 26 | 0.349 | 0.346 | 0.610 |
| -256..-129 | 95 | 0.573 | 0.589 | 0.746 |
| -128..-65 | 148 | 0.737 | 0.757 | 0.814 |
| -64..-1 | 168 | 0.856 | 0.869 | 0.825 |
| 0..63 | 101 | 0.872 | 0.871 | 0.738 |
| 64..127 | 122 | 0.903 | 0.902 | 0.775 |
| 128..255 | 234 | 0.899 | 0.897 | 0.725 |
| >=256 | 124 | 0.813 | 0.806 | 0.695 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 1405 | 0.634 | nan | 0.541 | 0.658 |
| end | 1405 | 0.629 | 0.800 | 0.597 | 0.584 |

## gen_test_heldout_flat

accuracy 0.490, median thinking tokens 321, gold mentioned in thinking 0.559

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1857 | 0.474 | 0.509 | 0.652 | 0.303 | 0.356 | 0.322 | 0.719 |
| (0.0, 0.2] | 691 | 0.413 | 0.430 | 0.695 | 0.231 | 0.378 | 0.254 | 0.701 |
| (0.2, 0.4] | 1169 | 0.417 | 0.421 | 0.802 | 0.156 | 0.564 | 0.239 | 0.724 |
| (0.4, 0.6] | 1046 | 0.409 | 0.413 | 0.906 | 0.086 | 0.781 | 0.229 | 0.726 |
| (0.6, 0.8] | 1008 | 0.414 | 0.420 | 0.941 | 0.055 | 0.869 | 0.241 | 0.705 |
| (0.8, 1.0] | 502 | 0.361 | 0.367 | 0.944 | 0.046 | 0.898 | 0.226 | 0.699 |
| 1 (end) | 1857 | 0.481 | 0.481 | 0.967 | 0.013 | 0.992 | 0.243 | 0.723 |

free-run stated confidence at the end: Brier 0.217, AUROC 0.725 (forced end: Brier 0.243, AUROC 0.723)

### Start vs end of thinking

- gold greedy: 0.509 at t=0 -> 0.481 at the end; wrong->right 0.137, right->wrong 0.165
- p_gold: mean 0.474 -> 0.481; rose > 0.1 on 0.268, fell > 0.1 on 0.309

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.32 of the thinking (token 93 of 306); final answer right on 0.853

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 177 | 0.439 | 0.469 | 0.432 |
| -256..-129 | 405 | 0.545 | 0.583 | 0.615 |
| -128..-65 | 661 | 0.632 | 0.661 | 0.728 |
| -64..-1 | 669 | 0.637 | 0.674 | 0.750 |
| 0..63 | 422 | 0.805 | 0.813 | 0.619 |
| 64..127 | 504 | 0.854 | 0.861 | 0.663 |
| 128..255 | 957 | 0.854 | 0.860 | 0.654 |
| >=256 | 450 | 0.797 | 0.800 | 0.543 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5717 | 0.600 | nan | 0.548 | 0.730 |
| end | 5717 | 0.608 | 0.687 | 0.572 | 0.664 |

## gen_test_seen_flat

accuracy 0.448, median thinking tokens 347, gold mentioned in thinking 0.516

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1358 | 0.495 | 0.516 | 0.699 | 0.329 | 0.310 | 0.328 | 0.731 |
| (0.0, 0.2] | 666 | 0.450 | 0.468 | 0.761 | 0.273 | 0.254 | 0.227 | 0.756 |
| (0.2, 0.4] | 895 | 0.410 | 0.410 | 0.837 | 0.138 | 0.520 | 0.218 | 0.752 |
| (0.4, 0.6] | 830 | 0.370 | 0.371 | 0.932 | 0.042 | 0.824 | 0.206 | 0.749 |
| (0.6, 0.8] | 813 | 0.382 | 0.379 | 0.962 | 0.017 | 0.935 | 0.197 | 0.771 |
| (0.8, 1.0] | 394 | 0.354 | 0.355 | 0.978 | 0.010 | 0.987 | 0.202 | 0.757 |
| 1 (end) | 1358 | 0.443 | 0.443 | 0.984 | 0.004 | 0.997 | 0.201 | 0.770 |

free-run stated confidence at the end: Brier 0.200, AUROC 0.757 (forced end: Brier 0.201, AUROC 0.770)

### Start vs end of thinking

- gold greedy: 0.516 at t=0 -> 0.443 at the end; wrong->right 0.114, right->wrong 0.187
- p_gold: mean 0.495 -> 0.443; rose > 0.1 on 0.234, fell > 0.1 on 0.365

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.32 of the thinking (token 102 of 331); final answer right on 0.862

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 72 | 0.462 | 0.472 | 0.569 |
| -256..-129 | 301 | 0.554 | 0.578 | 0.662 |
| -128..-65 | 495 | 0.662 | 0.689 | 0.749 |
| -64..-1 | 437 | 0.731 | 0.762 | 0.707 |
| 0..63 | 294 | 0.809 | 0.810 | 0.631 |
| 64..127 | 375 | 0.865 | 0.869 | 0.634 |
| 128..255 | 678 | 0.860 | 0.861 | 0.633 |
| >=256 | 366 | 0.791 | 0.792 | 0.620 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4298 | 0.586 | nan | 0.517 | 0.753 |
| end | 4298 | 0.595 | 0.729 | 0.561 | 0.635 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 1856 | 0.355 | 0.627 |
| gen_test_heldout_flat | own_conf_end | 1856 | 0.295 | 0.627 |
| gen_test_heldout_flat | stated | 1857 | 0.271 | 0.630 |
| gen_test_heldout_flat | p_gold_t0 | 1857 | 0.249 | 0.728 |
| gen_test_seen_flat | own_conf_t0 | 1356 | 0.333 | 0.646 |
| gen_test_seen_flat | own_conf_end | 1356 | 0.257 | 0.672 |
| gen_test_seen_flat | stated | 1358 | 0.259 | 0.653 |
| gen_test_seen_flat | p_gold_t0 | 1358 | 0.228 | 0.756 |

