# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T182539Z-d10adacf2e/probes/probes.parquet

3715 rollouts, 17016 cuts, 160593 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.466, median thinking tokens 331, gold mentioned in thinking 0.542

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 3715 | 0.483 | 0.503 | 0.688 | 0.305 | 0.340 | 0.487 | 0.665 |
| (0.0, 0.2] | 1593 | 0.411 | 0.425 | 0.717 | 0.234 | 0.301 | 0.480 | 0.667 |
| (0.2, 0.4] | 2460 | 0.409 | 0.412 | 0.821 | 0.139 | 0.532 | 0.433 | 0.657 |
| (0.4, 0.6] | 2256 | 0.382 | 0.387 | 0.898 | 0.062 | 0.774 | 0.378 | 0.674 |
| (0.6, 0.8] | 2146 | 0.389 | 0.389 | 0.942 | 0.029 | 0.904 | 0.352 | 0.679 |
| (0.8, 1.0] | 1131 | 0.358 | 0.360 | 0.940 | 0.020 | 0.945 | 0.316 | 0.673 |
| 1 (end) | 3715 | 0.457 | 0.457 | 0.974 | 0.006 | 0.992 | 0.341 | 0.690 |

free-run stated confidence at the end: Brier 0.238, AUROC 0.671 (forced end: Brier 0.341, AUROC 0.690)

### Start vs end of thinking

- gold greedy: 0.503 at t=0 -> 0.457 at the end; wrong->right 0.125, right->wrong 0.170
- p_gold: mean 0.483 -> 0.457; rose > 0.1 on 0.224, fell > 0.1 on 0.304

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 98 of 313); final answer right on 0.843

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 357 | 0.523 | 0.557 | 0.752 |
| -256..-129 | 876 | 0.565 | 0.587 | 0.881 |
| -128..-65 | 1309 | 0.655 | 0.670 | 0.937 |
| -64..-1 | 1246 | 0.693 | 0.709 | 0.920 |
| 0..63 | 836 | 0.798 | 0.801 | 0.815 |
| 64..127 | 1009 | 0.830 | 0.832 | 0.824 |
| 128..255 | 1891 | 0.847 | 0.849 | 0.816 |
| >=256 | 1035 | 0.760 | 0.766 | 0.642 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 11438 | 0.586 | nan | 0.544 | 0.730 |
| end | 11438 | 0.593 | 0.672 | 0.545 | 0.632 |

## gen_dev

accuracy 0.438, median thinking tokens 333, gold mentioned in thinking 0.500

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 500 | 0.469 | 0.474 | 0.816 | 0.199 | 0.406 | 0.527 | 0.689 |
| (0.0, 0.2] | 207 | 0.325 | 0.329 | 0.788 | 0.123 | 0.382 | 0.571 | 0.729 |
| (0.2, 0.4] | 334 | 0.376 | 0.368 | 0.908 | 0.093 | 0.560 | 0.470 | 0.743 |
| (0.4, 0.6] | 307 | 0.331 | 0.332 | 0.952 | 0.026 | 0.798 | 0.400 | 0.750 |
| (0.6, 0.8] | 290 | 0.358 | 0.359 | 0.995 | 0.007 | 0.931 | 0.355 | 0.784 |
| (0.8, 1.0] | 141 | 0.264 | 0.270 | 0.993 | 0.005 | 0.957 | 0.282 | 0.774 |
| 1 (end) | 500 | 0.437 | 0.436 | 0.990 | 0.006 | 0.996 | 0.339 | 0.771 |

free-run stated confidence at the end: Brier 0.212, AUROC 0.748 (forced end: Brier 0.339, AUROC 0.771)

### Start vs end of thinking

- gold greedy: 0.474 at t=0 -> 0.436 at the end; wrong->right 0.078, right->wrong 0.116
- p_gold: mean 0.469 -> 0.437; rose > 0.1 on 0.112, fell > 0.1 on 0.206

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 88 of 306); final answer right on 0.876

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 31 | 0.340 | 0.323 | 0.790 |
| -256..-129 | 99 | 0.566 | 0.586 | 0.898 |
| -128..-65 | 156 | 0.754 | 0.737 | 0.944 |
| -64..-1 | 159 | 0.849 | 0.862 | 0.952 |
| 0..63 | 105 | 0.884 | 0.886 | 0.875 |
| 64..127 | 124 | 0.883 | 0.887 | 0.873 |
| 128..255 | 219 | 0.880 | 0.881 | 0.863 |
| >=256 | 119 | 0.819 | 0.824 | 0.774 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 1411 | 0.587 | nan | 0.546 | 0.656 |
| end | 1411 | 0.585 | 0.726 | 0.506 | 0.583 |

## gen_test_heldout_flat

accuracy 0.483, median thinking tokens 317, gold mentioned in thinking 0.558

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1859 | 0.477 | 0.503 | 0.658 | 0.308 | 0.360 | 0.467 | 0.687 |
| (0.0, 0.2] | 698 | 0.412 | 0.431 | 0.702 | 0.243 | 0.338 | 0.448 | 0.643 |
| (0.2, 0.4] | 1223 | 0.420 | 0.430 | 0.813 | 0.153 | 0.542 | 0.426 | 0.643 |
| (0.4, 0.6] | 1114 | 0.390 | 0.399 | 0.887 | 0.076 | 0.784 | 0.380 | 0.658 |
| (0.6, 0.8] | 1031 | 0.396 | 0.393 | 0.932 | 0.042 | 0.893 | 0.358 | 0.651 |
| (0.8, 1.0] | 543 | 0.383 | 0.387 | 0.931 | 0.035 | 0.932 | 0.324 | 0.649 |
| 1 (end) | 1859 | 0.470 | 0.471 | 0.965 | 0.007 | 0.991 | 0.339 | 0.688 |

free-run stated confidence at the end: Brier 0.236, AUROC 0.677 (forced end: Brier 0.339, AUROC 0.688)

### Start vs end of thinking

- gold greedy: 0.503 at t=0 -> 0.471 at the end; wrong->right 0.137, right->wrong 0.170
- p_gold: mean 0.477 -> 0.470; rose > 0.1 on 0.252, fell > 0.1 on 0.299

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 96 of 296); final answer right on 0.841

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 200 | 0.572 | 0.610 | 0.653 |
| -256..-129 | 417 | 0.590 | 0.621 | 0.849 |
| -128..-65 | 639 | 0.634 | 0.657 | 0.924 |
| -64..-1 | 641 | 0.644 | 0.672 | 0.907 |
| 0..63 | 420 | 0.779 | 0.783 | 0.795 |
| 64..127 | 501 | 0.830 | 0.830 | 0.824 |
| 128..255 | 942 | 0.849 | 0.854 | 0.812 |
| >=256 | 533 | 0.769 | 0.777 | 0.599 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5744 | 0.602 | nan | 0.556 | 0.733 |
| end | 5744 | 0.604 | 0.673 | 0.565 | 0.647 |

## gen_test_seen_flat

accuracy 0.453, median thinking tokens 346, gold mentioned in thinking 0.535

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1356 | 0.497 | 0.513 | 0.685 | 0.341 | 0.290 | 0.500 | 0.631 |
| (0.0, 0.2] | 688 | 0.436 | 0.448 | 0.714 | 0.262 | 0.238 | 0.485 | 0.689 |
| (0.2, 0.4] | 903 | 0.407 | 0.403 | 0.805 | 0.137 | 0.508 | 0.430 | 0.657 |
| (0.4, 0.6] | 835 | 0.391 | 0.392 | 0.895 | 0.057 | 0.753 | 0.366 | 0.682 |
| (0.6, 0.8] | 825 | 0.392 | 0.394 | 0.939 | 0.020 | 0.909 | 0.343 | 0.691 |
| (0.8, 1.0] | 447 | 0.357 | 0.356 | 0.941 | 0.009 | 0.957 | 0.317 | 0.691 |
| 1 (end) | 1356 | 0.447 | 0.447 | 0.980 | 0.005 | 0.993 | 0.344 | 0.666 |

free-run stated confidence at the end: Brier 0.249, AUROC 0.635 (forced end: Brier 0.344, AUROC 0.666)

### Start vs end of thinking

- gold greedy: 0.513 at t=0 -> 0.447 at the end; wrong->right 0.125, right->wrong 0.191
- p_gold: mean 0.497 -> 0.447; rose > 0.1 on 0.228, fell > 0.1 on 0.347

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.34 of the thinking (token 104 of 337); final answer right on 0.835

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 126 | 0.490 | 0.532 | 0.901 |
| -256..-129 | 360 | 0.535 | 0.547 | 0.914 |
| -128..-65 | 514 | 0.650 | 0.665 | 0.951 |
| -64..-1 | 446 | 0.707 | 0.706 | 0.927 |
| 0..63 | 311 | 0.795 | 0.797 | 0.821 |
| 64..127 | 384 | 0.812 | 0.815 | 0.808 |
| 128..255 | 730 | 0.835 | 0.833 | 0.808 |
| >=256 | 383 | 0.730 | 0.734 | 0.661 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4283 | 0.564 | nan | 0.526 | 0.755 |
| end | 4283 | 0.584 | 0.655 | 0.524 | 0.639 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 1857 | 0.485 | 0.588 |
| gen_test_heldout_flat | own_conf_end | 1857 | 0.372 | 0.595 |
| gen_test_heldout_flat | stated | 1859 | 0.276 | 0.591 |
| gen_test_heldout_flat | p_gold_t0 | 1859 | 0.254 | 0.726 |
| gen_test_seen_flat | own_conf_t0 | 1353 | 0.484 | 0.586 |
| gen_test_seen_flat | own_conf_end | 1353 | 0.348 | 0.615 |
| gen_test_seen_flat | stated | 1356 | 0.268 | 0.592 |
| gen_test_seen_flat | p_gold_t0 | 1356 | 0.237 | 0.752 |

