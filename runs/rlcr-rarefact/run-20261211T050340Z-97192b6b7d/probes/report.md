# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261211T050340Z-97192b6b7d/probes/probes.parquet

4203 rollouts, 18541 cuts, 176455 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.464, median thinking tokens 326, gold mentioned in thinking 0.534

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 4203 | 0.476 | 0.503 | 0.696 | 0.285 | 0.341 | 0.499 | 0.674 |
| (0.0, 0.2] | 1717 | 0.408 | 0.423 | 0.717 | 0.224 | 0.315 | 0.549 | 0.630 |
| (0.2, 0.4] | 2621 | 0.390 | 0.399 | 0.820 | 0.134 | 0.544 | 0.544 | 0.653 |
| (0.4, 0.6] | 2420 | 0.379 | 0.379 | 0.914 | 0.049 | 0.810 | 0.518 | 0.665 |
| (0.6, 0.8] | 2256 | 0.361 | 0.363 | 0.936 | 0.026 | 0.907 | 0.508 | 0.674 |
| (0.8, 1.0] | 1121 | 0.334 | 0.335 | 0.938 | 0.023 | 0.934 | 0.447 | 0.648 |
| 1 (end) | 4203 | 0.455 | 0.454 | 0.972 | 0.006 | 0.994 | 0.429 | 0.691 |

free-run stated confidence at the end: Brier 0.379, AUROC 0.672 (forced end: Brier 0.429, AUROC 0.691)

### Start vs end of thinking

- gold greedy: 0.503 at t=0 -> 0.454 at the end; wrong->right 0.117, right->wrong 0.166
- p_gold: mean 0.476 -> 0.455; rose > 0.1 on 0.219, fell > 0.1 on 0.311

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 96 of 306); final answer right on 0.851

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 336 | 0.474 | 0.497 | 0.874 |
| -256..-129 | 866 | 0.545 | 0.580 | 0.949 |
| -128..-65 | 1479 | 0.646 | 0.671 | 0.982 |
| -64..-1 | 1381 | 0.707 | 0.731 | 0.980 |
| 0..63 | 877 | 0.804 | 0.811 | 0.945 |
| 64..127 | 1130 | 0.837 | 0.835 | 0.949 |
| 128..255 | 2019 | 0.851 | 0.852 | 0.946 |
| >=256 | 1039 | 0.753 | 0.754 | 0.864 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 12750 | 0.597 | nan | 0.549 | 0.718 |
| end | 12750 | 0.569 | 0.670 | 0.554 | 0.624 |

## dev

accuracy 0.461, median thinking tokens 326, gold mentioned in thinking 0.516

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 996 | 0.463 | 0.471 | 0.785 | 0.188 | 0.388 | 0.512 | 0.705 |
| (0.0, 0.2] | 413 | 0.343 | 0.351 | 0.742 | 0.132 | 0.339 | 0.601 | 0.692 |
| (0.2, 0.4] | 594 | 0.379 | 0.380 | 0.859 | 0.097 | 0.537 | 0.561 | 0.715 |
| (0.4, 0.6] | 575 | 0.370 | 0.374 | 0.945 | 0.032 | 0.812 | 0.540 | 0.733 |
| (0.6, 0.8] | 535 | 0.352 | 0.353 | 0.950 | 0.012 | 0.920 | 0.526 | 0.731 |
| (0.8, 1.0] | 260 | 0.321 | 0.323 | 0.971 | 0.011 | 0.973 | 0.458 | 0.717 |
| 1 (end) | 996 | 0.453 | 0.453 | 0.977 | 0.005 | 0.994 | 0.437 | 0.752 |

free-run stated confidence at the end: Brier 0.389, AUROC 0.708 (forced end: Brier 0.437, AUROC 0.752)

### Start vs end of thinking

- gold greedy: 0.471 at t=0 -> 0.453 at the end; wrong->right 0.089, right->wrong 0.107
- p_gold: mean 0.463 -> 0.453; rose > 0.1 on 0.133, fell > 0.1 on 0.211

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 87 of 303); final answer right on 0.889

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 45 | 0.504 | 0.533 | 0.999 |
| -256..-129 | 163 | 0.533 | 0.540 | 0.987 |
| -128..-65 | 326 | 0.716 | 0.727 | 0.997 |
| -64..-1 | 327 | 0.806 | 0.807 | 0.995 |
| 0..63 | 186 | 0.878 | 0.882 | 0.981 |
| 64..127 | 267 | 0.885 | 0.891 | 0.977 |
| 128..255 | 456 | 0.867 | 0.868 | 0.973 |
| >=256 | 252 | 0.843 | 0.845 | 0.910 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 2735 | 0.595 | nan | 0.553 | 0.649 |
| end | 2735 | 0.618 | 0.739 | 0.587 | 0.587 |

## test_heldout_flat

accuracy 0.483, median thinking tokens 315, gold mentioned in thinking 0.553

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1855 | 0.472 | 0.509 | 0.655 | 0.302 | 0.354 | 0.472 | 0.690 |
| (0.0, 0.2] | 678 | 0.421 | 0.431 | 0.690 | 0.238 | 0.363 | 0.474 | 0.635 |
| (0.2, 0.4] | 1140 | 0.393 | 0.407 | 0.790 | 0.143 | 0.568 | 0.508 | 0.625 |
| (0.4, 0.6] | 1049 | 0.391 | 0.389 | 0.877 | 0.069 | 0.798 | 0.474 | 0.647 |
| (0.6, 0.8] | 961 | 0.373 | 0.378 | 0.920 | 0.040 | 0.876 | 0.462 | 0.658 |
| (0.8, 1.0] | 490 | 0.342 | 0.349 | 0.902 | 0.028 | 0.900 | 0.385 | 0.657 |
| 1 (end) | 1855 | 0.470 | 0.470 | 0.964 | 0.009 | 0.993 | 0.408 | 0.675 |

free-run stated confidence at the end: Brier 0.359, AUROC 0.669 (forced end: Brier 0.408, AUROC 0.675)

### Start vs end of thinking

- gold greedy: 0.509 at t=0 -> 0.470 at the end; wrong->right 0.133, right->wrong 0.173
- p_gold: mean 0.472 -> 0.470; rose > 0.1 on 0.257, fell > 0.1 on 0.315

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 94 of 297); final answer right on 0.841

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 183 | 0.451 | 0.464 | 0.813 |
| -256..-129 | 393 | 0.542 | 0.585 | 0.938 |
| -128..-65 | 650 | 0.621 | 0.652 | 0.973 |
| -64..-1 | 619 | 0.643 | 0.677 | 0.976 |
| 0..63 | 396 | 0.786 | 0.798 | 0.926 |
| 64..127 | 510 | 0.819 | 0.818 | 0.934 |
| 128..255 | 891 | 0.845 | 0.847 | 0.930 |
| >=256 | 471 | 0.732 | 0.735 | 0.823 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5730 | 0.610 | nan | 0.554 | 0.731 |
| end | 5730 | 0.559 | 0.651 | 0.549 | 0.651 |

## test_seen_flat

accuracy 0.440, median thinking tokens 336, gold mentioned in thinking 0.521

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1352 | 0.490 | 0.518 | 0.690 | 0.333 | 0.290 | 0.526 | 0.636 |
| (0.0, 0.2] | 626 | 0.436 | 0.462 | 0.733 | 0.271 | 0.248 | 0.597 | 0.614 |
| (0.2, 0.4] | 887 | 0.394 | 0.401 | 0.833 | 0.145 | 0.517 | 0.579 | 0.660 |
| (0.4, 0.6] | 796 | 0.371 | 0.369 | 0.943 | 0.035 | 0.824 | 0.559 | 0.649 |
| (0.6, 0.8] | 760 | 0.352 | 0.350 | 0.947 | 0.018 | 0.938 | 0.552 | 0.665 |
| (0.8, 1.0] | 371 | 0.333 | 0.323 | 0.968 | 0.026 | 0.951 | 0.522 | 0.615 |
| 1 (end) | 1352 | 0.435 | 0.433 | 0.982 | 0.005 | 0.995 | 0.452 | 0.669 |

free-run stated confidence at the end: Brier 0.400, AUROC 0.652 (forced end: Brier 0.452, AUROC 0.669)

### Start vs end of thinking

- gold greedy: 0.518 at t=0 -> 0.433 at the end; wrong->right 0.114, right->wrong 0.199
- p_gold: mean 0.490 -> 0.435; rose > 0.1 on 0.229, fell > 0.1 on 0.379

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 102 of 324); final answer right on 0.837

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 108 | 0.500 | 0.537 | 0.925 |
| -256..-129 | 310 | 0.555 | 0.594 | 0.943 |
| -128..-65 | 503 | 0.634 | 0.660 | 0.984 |
| -64..-1 | 435 | 0.723 | 0.749 | 0.974 |
| 0..63 | 295 | 0.781 | 0.783 | 0.948 |
| 64..127 | 353 | 0.827 | 0.819 | 0.951 |
| 128..255 | 672 | 0.848 | 0.847 | 0.948 |
| >=256 | 316 | 0.713 | 0.709 | 0.888 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4285 | 0.579 | nan | 0.533 | 0.753 |
| end | 4285 | 0.552 | 0.648 | 0.548 | 0.629 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| test_heldout_flat | own_conf_t0 | 1855 | 0.488 | 0.588 |
| test_heldout_flat | own_conf_end | 1855 | 0.430 | 0.588 |
| test_heldout_flat | stated | 1855 | 0.383 | 0.587 |
| test_heldout_flat | p_gold_t0 | 1855 | 0.248 | 0.728 |
| test_seen_flat | own_conf_t0 | 1349 | 0.487 | 0.597 |
| test_seen_flat | own_conf_end | 1349 | 0.424 | 0.615 |
| test_seen_flat | stated | 1352 | 0.380 | 0.600 |
| test_seen_flat | p_gold_t0 | 1352 | 0.227 | 0.757 |

