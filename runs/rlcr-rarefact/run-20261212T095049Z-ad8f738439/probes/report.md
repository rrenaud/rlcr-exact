# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T095049Z-ad8f738439/probes/probes.parquet

3701 rollouts, 16421 cuts, 154954 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.464, median thinking tokens 328, gold mentioned in thinking 0.536

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 3701 | 0.474 | 0.501 | 0.678 | 0.297 | 0.338 | 0.194 | 0.793 |
| (0.0, 0.2] | 1502 | 0.415 | 0.432 | 0.723 | 0.239 | 0.304 | 0.192 | 0.766 |
| (0.2, 0.4] | 2356 | 0.406 | 0.416 | 0.818 | 0.151 | 0.520 | 0.187 | 0.787 |
| (0.4, 0.6] | 2123 | 0.367 | 0.370 | 0.910 | 0.059 | 0.804 | 0.188 | 0.771 |
| (0.6, 0.8] | 2000 | 0.370 | 0.369 | 0.943 | 0.034 | 0.909 | 0.189 | 0.767 |
| (0.8, 1.0] | 1038 | 0.353 | 0.356 | 0.953 | 0.038 | 0.953 | 0.184 | 0.767 |
| 1 (end) | 3701 | 0.457 | 0.456 | 0.976 | 0.007 | 0.992 | 0.188 | 0.804 |

free-run stated confidence at the end: Brier 0.184, AUROC 0.797 (forced end: Brier 0.188, AUROC 0.804)

### Start vs end of thinking

- gold greedy: 0.501 at t=0 -> 0.456 at the end; wrong->right 0.126, right->wrong 0.171
- p_gold: mean 0.474 -> 0.457; rose > 0.1 on 0.244, fell > 0.1 on 0.330

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 97 of 311); final answer right on 0.852

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 321 | 0.478 | 0.533 | 0.392 |
| -256..-129 | 792 | 0.547 | 0.590 | 0.473 |
| -128..-65 | 1325 | 0.637 | 0.656 | 0.548 |
| -64..-1 | 1210 | 0.697 | 0.723 | 0.557 |
| 0..63 | 817 | 0.803 | 0.807 | 0.509 |
| 64..127 | 956 | 0.835 | 0.838 | 0.528 |
| 128..255 | 1866 | 0.849 | 0.849 | 0.532 |
| >=256 | 940 | 0.713 | 0.719 | 0.488 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 11400 | 0.641 | nan | 0.552 | 0.726 |
| end | 11400 | 0.643 | 0.768 | 0.588 | 0.653 |

## gen_dev

accuracy 0.438, median thinking tokens 332, gold mentioned in thinking 0.480

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 498 | 0.467 | 0.486 | 0.809 | 0.201 | 0.394 | 0.179 | 0.855 |
| (0.0, 0.2] | 206 | 0.376 | 0.398 | 0.843 | 0.119 | 0.330 | 0.165 | 0.859 |
| (0.2, 0.4] | 295 | 0.345 | 0.353 | 0.884 | 0.092 | 0.532 | 0.156 | 0.872 |
| (0.4, 0.6] | 290 | 0.349 | 0.341 | 0.958 | 0.024 | 0.824 | 0.160 | 0.864 |
| (0.6, 0.8] | 250 | 0.304 | 0.300 | 0.983 | 0.013 | 0.932 | 0.161 | 0.837 |
| (0.8, 1.0] | 125 | 0.342 | 0.336 | 0.978 | 0.008 | 0.968 | 0.150 | 0.881 |
| 1 (end) | 498 | 0.434 | 0.432 | 0.987 | 0.003 | 0.994 | 0.170 | 0.862 |

free-run stated confidence at the end: Brier 0.153, AUROC 0.849 (forced end: Brier 0.170, AUROC 0.862)

### Start vs end of thinking

- gold greedy: 0.486 at t=0 -> 0.432 at the end; wrong->right 0.066, right->wrong 0.120
- p_gold: mean 0.467 -> 0.434; rose > 0.1 on 0.124, fell > 0.1 on 0.225

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.30 of the thinking (token 86 of 303); final answer right on 0.904

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 22 | 0.303 | 0.364 | 0.384 |
| -256..-129 | 77 | 0.579 | 0.623 | 0.530 |
| -128..-65 | 151 | 0.738 | 0.748 | 0.611 |
| -64..-1 | 145 | 0.844 | 0.855 | 0.628 |
| 0..63 | 93 | 0.868 | 0.871 | 0.574 |
| 64..127 | 118 | 0.905 | 0.907 | 0.597 |
| 128..255 | 212 | 0.900 | 0.901 | 0.597 |
| >=256 | 110 | 0.857 | 0.855 | 0.572 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 1403 | 0.672 | nan | 0.577 | 0.655 |
| end | 1403 | 0.679 | 0.838 | 0.637 | 0.598 |

## gen_test_heldout_flat

accuracy 0.485, median thinking tokens 314, gold mentioned in thinking 0.563

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1852 | 0.469 | 0.508 | 0.644 | 0.305 | 0.351 | 0.197 | 0.778 |
| (0.0, 0.2] | 660 | 0.406 | 0.426 | 0.676 | 0.253 | 0.356 | 0.200 | 0.725 |
| (0.2, 0.4] | 1145 | 0.410 | 0.421 | 0.785 | 0.169 | 0.534 | 0.195 | 0.757 |
| (0.4, 0.6] | 1031 | 0.375 | 0.382 | 0.883 | 0.085 | 0.784 | 0.198 | 0.732 |
| (0.6, 0.8] | 961 | 0.388 | 0.387 | 0.932 | 0.050 | 0.892 | 0.196 | 0.750 |
| (0.8, 1.0] | 521 | 0.364 | 0.369 | 0.952 | 0.051 | 0.944 | 0.196 | 0.719 |
| 1 (end) | 1852 | 0.475 | 0.474 | 0.968 | 0.010 | 0.991 | 0.194 | 0.788 |

free-run stated confidence at the end: Brier 0.194, AUROC 0.778 (forced end: Brier 0.194, AUROC 0.788)

### Start vs end of thinking

- gold greedy: 0.508 at t=0 -> 0.474 at the end; wrong->right 0.142, right->wrong 0.175
- p_gold: mean 0.469 -> 0.475; rose > 0.1 on 0.275, fell > 0.1 on 0.321

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 94 of 297); final answer right on 0.841

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 200 | 0.516 | 0.560 | 0.386 |
| -256..-129 | 400 | 0.545 | 0.593 | 0.474 |
| -128..-65 | 654 | 0.616 | 0.647 | 0.540 |
| -64..-1 | 640 | 0.646 | 0.680 | 0.560 |
| 0..63 | 405 | 0.801 | 0.805 | 0.502 |
| 64..127 | 485 | 0.808 | 0.812 | 0.524 |
| 128..255 | 975 | 0.837 | 0.836 | 0.527 |
| >=256 | 441 | 0.698 | 0.707 | 0.464 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5719 | 0.643 | nan | 0.562 | 0.730 |
| end | 5719 | 0.640 | 0.749 | 0.587 | 0.679 |

## gen_test_seen_flat

accuracy 0.444, median thinking tokens 344, gold mentioned in thinking 0.520

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1351 | 0.483 | 0.499 | 0.682 | 0.323 | 0.299 | 0.194 | 0.792 |
| (0.0, 0.2] | 636 | 0.437 | 0.450 | 0.734 | 0.264 | 0.242 | 0.192 | 0.778 |
| (0.2, 0.4] | 916 | 0.420 | 0.429 | 0.842 | 0.150 | 0.498 | 0.186 | 0.801 |
| (0.4, 0.6] | 802 | 0.362 | 0.364 | 0.928 | 0.039 | 0.822 | 0.186 | 0.788 |
| (0.6, 0.8] | 789 | 0.369 | 0.369 | 0.947 | 0.022 | 0.923 | 0.190 | 0.773 |
| (0.8, 1.0] | 392 | 0.343 | 0.347 | 0.946 | 0.030 | 0.959 | 0.180 | 0.797 |
| 1 (end) | 1351 | 0.440 | 0.440 | 0.985 | 0.005 | 0.993 | 0.188 | 0.805 |

free-run stated confidence at the end: Brier 0.180, AUROC 0.805 (forced end: Brier 0.188, AUROC 0.805)

### Start vs end of thinking

- gold greedy: 0.499 at t=0 -> 0.440 at the end; wrong->right 0.125, right->wrong 0.184
- p_gold: mean 0.483 -> 0.440; rose > 0.1 on 0.245, fell > 0.1 on 0.382

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.33 of the thinking (token 105 of 334); final answer right on 0.851

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 99 | 0.440 | 0.515 | 0.405 |
| -256..-129 | 315 | 0.542 | 0.578 | 0.457 |
| -128..-65 | 520 | 0.635 | 0.640 | 0.540 |
| -64..-1 | 425 | 0.723 | 0.744 | 0.530 |
| 0..63 | 319 | 0.787 | 0.790 | 0.499 |
| 64..127 | 353 | 0.848 | 0.850 | 0.510 |
| 128..255 | 679 | 0.850 | 0.853 | 0.518 |
| >=256 | 389 | 0.690 | 0.694 | 0.490 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4278 | 0.628 | nan | 0.534 | 0.749 |
| end | 4278 | 0.634 | 0.770 | 0.581 | 0.647 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 1851 | 0.236 | 0.645 |
| gen_test_heldout_flat | own_conf_end | 1851 | 0.233 | 0.653 |
| gen_test_heldout_flat | stated | 1852 | 0.259 | 0.646 |
| gen_test_heldout_flat | p_gold_t0 | 1852 | 0.245 | 0.729 |
| gen_test_seen_flat | own_conf_t0 | 1350 | 0.226 | 0.676 |
| gen_test_seen_flat | own_conf_end | 1350 | 0.224 | 0.687 |
| gen_test_seen_flat | stated | 1351 | 0.244 | 0.684 |
| gen_test_seen_flat | p_gold_t0 | 1351 | 0.223 | 0.759 |

