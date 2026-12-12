# E0 probe eval: /data/gpuq-runs/rrenaud/rlcr-rarefact/run-20261212T095049Z-0efc5c07a6/probes/probes.parquet

3702 rollouts, 16370 cuts, 154003 forced branches. p_gold = probability of writing a gold string (answer, aliases, tolerated years) when forced to answer at the cut; gold greedy = greedy decoding from the cut writes a gold string; own conf = forced E[confidence] for the rollout's own final answer, scored against its correctness.

## all

accuracy 0.455, median thinking tokens 326, gold mentioned in thinking 0.525

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 3702 | 0.478 | 0.501 | 0.689 | 0.302 | 0.333 | 0.183 | 0.816 |
| (0.0, 0.2] | 1503 | 0.411 | 0.413 | 0.731 | 0.229 | 0.329 | 0.187 | 0.788 |
| (0.2, 0.4] | 2333 | 0.405 | 0.417 | 0.825 | 0.155 | 0.529 | 0.184 | 0.793 |
| (0.4, 0.6] | 2080 | 0.370 | 0.372 | 0.922 | 0.050 | 0.815 | 0.181 | 0.792 |
| (0.6, 0.8] | 2036 | 0.367 | 0.367 | 0.954 | 0.026 | 0.923 | 0.179 | 0.791 |
| (0.8, 1.0] | 1014 | 0.338 | 0.340 | 0.960 | 0.022 | 0.944 | 0.173 | 0.795 |
| 1 (end) | 3702 | 0.449 | 0.448 | 0.976 | 0.007 | 0.992 | 0.179 | 0.808 |

free-run stated confidence at the end: Brier 0.181, AUROC 0.800 (forced end: Brier 0.179, AUROC 0.808)

### Start vs end of thinking

- gold greedy: 0.501 at t=0 -> 0.448 at the end; wrong->right 0.120, right->wrong 0.173
- p_gold: mean 0.478 -> 0.449; rose > 0.1 on 0.229, fell > 0.1 on 0.327

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.32 of the thinking (token 94 of 305); final answer right on 0.850

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 283 | 0.539 | 0.618 | 0.274 |
| -256..-129 | 738 | 0.547 | 0.576 | 0.338 |
| -128..-65 | 1269 | 0.641 | 0.655 | 0.453 |
| -64..-1 | 1213 | 0.703 | 0.731 | 0.478 |
| 0..63 | 789 | 0.814 | 0.815 | 0.429 |
| 64..127 | 949 | 0.827 | 0.827 | 0.466 |
| 128..255 | 1842 | 0.851 | 0.851 | 0.484 |
| >=256 | 894 | 0.764 | 0.768 | 0.414 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 11426 | 0.660 | nan | 0.562 | 0.728 |
| end | 11426 | 0.653 | 0.777 | 0.589 | 0.645 |

## gen_dev

accuracy 0.427, median thinking tokens 321, gold mentioned in thinking 0.479

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 499 | 0.468 | 0.477 | 0.832 | 0.197 | 0.399 | 0.142 | 0.872 |
| (0.0, 0.2] | 183 | 0.381 | 0.399 | 0.841 | 0.116 | 0.426 | 0.152 | 0.853 |
| (0.2, 0.4] | 287 | 0.362 | 0.366 | 0.922 | 0.115 | 0.505 | 0.122 | 0.885 |
| (0.4, 0.6] | 260 | 0.342 | 0.335 | 0.978 | 0.017 | 0.835 | 0.130 | 0.878 |
| (0.6, 0.8] | 241 | 0.333 | 0.328 | 0.992 | 0.017 | 0.946 | 0.127 | 0.882 |
| (0.8, 1.0] | 115 | 0.365 | 0.365 | 1.000 | 0.014 | 0.948 | 0.127 | 0.915 |
| 1 (end) | 499 | 0.424 | 0.421 | 0.990 | 0.002 | 0.992 | 0.148 | 0.867 |

free-run stated confidence at the end: Brier 0.154, AUROC 0.857 (forced end: Brier 0.148, AUROC 0.867)

### Start vs end of thinking

- gold greedy: 0.477 at t=0 -> 0.421 at the end; wrong->right 0.066, right->wrong 0.122
- p_gold: mean 0.468 -> 0.424; rose > 0.1 on 0.108, fell > 0.1 on 0.234

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.31 of the thinking (token 87 of 300); final answer right on 0.891

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 13 | 0.513 | 0.615 | 0.295 |
| -256..-129 | 74 | 0.587 | 0.595 | 0.410 |
| -128..-65 | 146 | 0.763 | 0.774 | 0.541 |
| -64..-1 | 151 | 0.860 | 0.881 | 0.584 |
| 0..63 | 85 | 0.905 | 0.894 | 0.554 |
| 64..127 | 113 | 0.897 | 0.894 | 0.572 |
| 128..255 | 220 | 0.913 | 0.909 | 0.584 |
| >=256 | 88 | 0.854 | 0.852 | 0.535 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 1408 | 0.685 | nan | 0.604 | 0.653 |
| end | 1408 | 0.653 | 0.844 | 0.614 | 0.596 |

## gen_test_heldout_flat

accuracy 0.481, median thinking tokens 315, gold mentioned in thinking 0.553

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1851 | 0.474 | 0.506 | 0.655 | 0.307 | 0.355 | 0.201 | 0.788 |
| (0.0, 0.2] | 669 | 0.402 | 0.402 | 0.695 | 0.219 | 0.360 | 0.209 | 0.751 |
| (0.2, 0.4] | 1149 | 0.420 | 0.434 | 0.794 | 0.161 | 0.552 | 0.208 | 0.764 |
| (0.4, 0.6] | 1028 | 0.376 | 0.380 | 0.885 | 0.067 | 0.793 | 0.199 | 0.763 |
| (0.6, 0.8] | 977 | 0.390 | 0.392 | 0.932 | 0.040 | 0.907 | 0.199 | 0.766 |
| (0.8, 1.0] | 532 | 0.357 | 0.361 | 0.936 | 0.030 | 0.949 | 0.196 | 0.750 |
| 1 (end) | 1851 | 0.470 | 0.469 | 0.968 | 0.009 | 0.993 | 0.193 | 0.784 |

free-run stated confidence at the end: Brier 0.194, AUROC 0.774 (forced end: Brier 0.193, AUROC 0.784)

### Start vs end of thinking

- gold greedy: 0.506 at t=0 -> 0.469 at the end; wrong->right 0.136, right->wrong 0.172
- p_gold: mean 0.474 -> 0.470; rose > 0.1 on 0.263, fell > 0.1 on 0.316

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.32 of the thinking (token 91 of 294); final answer right on 0.842

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 186 | 0.567 | 0.656 | 0.279 |
| -256..-129 | 380 | 0.543 | 0.582 | 0.348 |
| -128..-65 | 633 | 0.623 | 0.643 | 0.440 |
| -64..-1 | 639 | 0.651 | 0.684 | 0.468 |
| 0..63 | 396 | 0.796 | 0.798 | 0.409 |
| 64..127 | 497 | 0.813 | 0.815 | 0.449 |
| 128..255 | 931 | 0.840 | 0.840 | 0.471 |
| >=256 | 460 | 0.795 | 0.802 | 0.396 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 5719 | 0.654 | nan | 0.564 | 0.732 |
| end | 5719 | 0.657 | 0.750 | 0.588 | 0.671 |

## gen_test_seen_flat

accuracy 0.431, median thinking tokens 337, gold mentioned in thinking 0.505

### Gold curve and anytime calibration, by position in the thinking

| position | cuts | p_gold | gold_greedy | p_gold_if_right | p_gold_if_wrong | own_greedy | own_conf_brier | own_conf_auroc |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1352 | 0.488 | 0.502 | 0.689 | 0.336 | 0.279 | 0.173 | 0.836 |
| (0.0, 0.2] | 651 | 0.430 | 0.429 | 0.740 | 0.269 | 0.270 | 0.174 | 0.810 |
| (0.2, 0.4] | 897 | 0.400 | 0.410 | 0.844 | 0.161 | 0.508 | 0.172 | 0.808 |
| (0.4, 0.6] | 792 | 0.370 | 0.374 | 0.955 | 0.042 | 0.838 | 0.175 | 0.805 |
| (0.6, 0.8] | 818 | 0.351 | 0.350 | 0.972 | 0.014 | 0.936 | 0.172 | 0.803 |
| (0.8, 1.0] | 367 | 0.302 | 0.302 | 0.986 | 0.013 | 0.935 | 0.155 | 0.829 |
| 1 (end) | 1352 | 0.428 | 0.428 | 0.984 | 0.007 | 0.991 | 0.172 | 0.822 |

free-run stated confidence at the end: Brier 0.173, AUROC 0.817 (forced end: Brier 0.172, AUROC 0.822)

### Start vs end of thinking

- gold greedy: 0.502 at t=0 -> 0.428 at the end; wrong->right 0.118, right->wrong 0.192
- p_gold: mean 0.488 -> 0.428; rose > 0.1 on 0.227, fell > 0.1 on 0.377

### Aligned to the first gold mention in the thinking (rollouts that mention gold)

first mention at a median 0.32 of the thinking (token 100 of 324); final answer right on 0.849

| tokens after first mention | cuts | p_gold | gold_greedy | own_conf |
|---|---|---|---|---|
| <-256 | 84 | 0.482 | 0.536 | 0.260 |
| -256..-129 | 284 | 0.542 | 0.563 | 0.307 |
| -128..-65 | 490 | 0.626 | 0.635 | 0.443 |
| -64..-1 | 423 | 0.724 | 0.749 | 0.454 |
| 0..63 | 308 | 0.812 | 0.815 | 0.420 |
| 64..127 | 339 | 0.824 | 0.823 | 0.455 |
| 128..255 | 691 | 0.847 | 0.848 | 0.470 |
| >=256 | 346 | 0.699 | 0.702 | 0.408 |

### Judge: forced confidence on gold (y=1) vs wrong answers (neg, and own when wrong; y=0)

| cut | branches | auroc | in_view_only | within_logp_quintiles | logp_alone |
|---|---|---|---|---|---|
| start | 4299 | 0.658 | nan | 0.547 | 0.753 |
| end | 4299 | 0.648 | 0.792 | 0.586 | 0.637 |

## Predicting p-hat (fresh labels, flat sets)

Per item: forced confidence on the own answer at t=0 and at the end, the free-run stated confidence, and p_gold at t=0 (uses gold: a diagnostic, not a baseline). Compare reports/baselines-v4 in rare-facts-ds.

| set | predictor | items | brier | auroc |
|---|---|---|---|---|
| gen_test_heldout_flat | own_conf_t0 | 1850 | 0.269 | 0.647 |
| gen_test_heldout_flat | own_conf_end | 1850 | 0.251 | 0.650 |
| gen_test_heldout_flat | stated | 1851 | 0.250 | 0.645 |
| gen_test_heldout_flat | p_gold_t0 | 1851 | 0.248 | 0.729 |
| gen_test_seen_flat | own_conf_t0 | 1350 | 0.263 | 0.677 |
| gen_test_seen_flat | own_conf_end | 1350 | 0.240 | 0.681 |
| gen_test_seen_flat | stated | 1352 | 0.241 | 0.679 |
| gen_test_seen_flat | p_gold_t0 | 1352 | 0.229 | 0.755 |

