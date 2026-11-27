## Part 2a: ensemble of the 6 students

| imputer | ensemble val AUROC | val acc | seeds up vs baseline | Δ vs MICE-clip | paired p vs MICE-clip | seeds > MICE-clip | per-seed AUROC |
|---|---|---|---|---|---|---|---|
| MICE-clip | 0.675 ± 0.021 | 0.616 ± 0.017 | 4/5 | — | — | — | 0.680 / 0.642 / 0.695 / 0.689 / 0.669 |
| MissForest | 0.681 ± 0.012 | 0.629 ± 0.017 | 5/5 | +0.007 | 0.24 | 4/5 | 0.683 / 0.664 / 0.688 / 0.695 / 0.678 |
| LGBM mean (no sampling) | 0.672 ± 0.016 | 0.622 ± 0.012 | 4/5 | -0.003 | 0.53 | 2/5 | 0.666 / 0.651 / 0.680 / 0.693 / 0.668 |
| LGBM-S, M = 1 | 0.679 ± 0.026 | 0.644 ± 0.016 | 4/5 | +0.004 | 0.72 | 3/5 | 0.666 / 0.679 / 0.696 / 0.712 / 0.644 |
| LGBM-S, M = 5 | 0.680 ± 0.012 | 0.634 ± 0.016 | 4/5 | +0.005 | 0.61 | 3/5 | 0.666 / 0.676 / 0.683 / 0.699 / 0.673 |
| LGBM-S, M = 10 | 0.681 ± 0.012 | 0.635 ± 0.013 | 5/5 | +0.006 | 0.48 | 3/5 | 0.668 / 0.676 / 0.690 / 0.696 / 0.676 |
| MICE posterior, M = 1 | 0.624 ± 0.037 | 0.594 ± 0.030 | 3/5 | -0.051 | 0.06 | 1/5 | 0.609 / 0.648 / 0.677 / 0.592 / 0.593 |
| MICE posterior, M = 5 | 0.662 ± 0.025 | 0.616 ± 0.019 | 3/5 | -0.013 | 0.35 | 2/5 | 0.648 / 0.656 / 0.704 / 0.638 / 0.664 |
| MICE posterior, M = 10 | 0.669 ± 0.021 | 0.624 ± 0.014 | 3/5 | -0.006 | 0.64 | 3/5 | 0.650 / 0.666 / 0.701 / 0.653 / 0.675 |
| LGBM-S corrected, M = 1 | 0.673 ± 0.030 | 0.630 ± 0.022 | 4/5 | -0.002 | 0.90 | 2/5 | 0.661 / 0.679 / 0.687 / 0.708 / 0.630 |
| LGBM-S corrected, M = 5 | 0.678 ± 0.014 | 0.633 ± 0.009 | 5/5 | +0.003 | 0.69 | 2/5 | 0.669 / 0.674 / 0.684 / 0.700 / 0.664 |
| LGBM-S corrected, M = 10 | 0.679 ± 0.013 | 0.638 ± 0.017 | 4/5 | +0.005 | 0.61 | 3/5 | 0.664 / 0.676 / 0.691 / 0.696 / 0.670 |
| MICE-clip + MissForest (stage-11 "none", 12 members) | 0.684 ± 0.016 | 0.635 ± 0.019 | 5/5 | +0.010 | 0.04 | 5/5 | 0.685 / 0.660 / 0.696 / 0.700 / 0.683 |
| MICE-clip + MissForest + LGBM-S M = 10 (18 members) | 0.685 ± 0.014 | 0.636 ± 0.031 | 5/5 | +0.010 | 0.07 (vs stage-11 "none": Δ +0.001, p = 0.58) | 5/5 | 0.681 / 0.665 / 0.695 / 0.700 / 0.685 |
| MissForest + LGBM-S M = 10 (12 members) | 0.685 ± 0.010 | 0.633 ± 0.020 | 5/5 | +0.010 | 0.20 (vs stage-11 "none": Δ +0.000, p = 0.99) | 3/5 | 0.677 / 0.672 / 0.691 / 0.698 / 0.683 |

## Part 2a: mean val AUROC per student

| index | cat | rf | et | xgb | lgbm | lr |
|---|---|---|---|---|---|---|
| MICE-clip | 0.68 | 0.668 | 0.661 | 0.661 | 0.664 | 0.634 |
| MissForest | 0.687 | 0.674 | 0.653 | 0.664 | 0.672 | 0.648 |
| LGBM mean (no sampling) | 0.667 | 0.661 | 0.649 | 0.659 | 0.657 | 0.633 |
| LGBM-S, M = 1 | 0.664 | 0.659 | 0.661 | 0.651 | 0.658 | 0.634 |
| LGBM-S, M = 5 | 0.691 | 0.661 | 0.655 | 0.667 | 0.669 | 0.639 |
| LGBM-S, M = 10 | 0.698 | 0.666 | 0.657 | 0.673 | 0.672 | 0.636 |
| MICE posterior, M = 1 | 0.6 | 0.618 | 0.612 | 0.605 | 0.615 | 0.591 |
| MICE posterior, M = 5 | 0.674 | 0.654 | 0.636 | 0.663 | 0.666 | 0.608 |
| MICE posterior, M = 10 | 0.687 | 0.661 | 0.646 | 0.669 | 0.669 | 0.619 |
| LGBM-S corrected, M = 1 | 0.655 | 0.655 | 0.653 | 0.652 | 0.658 | 0.626 |
| LGBM-S corrected, M = 5 | 0.696 | 0.661 | 0.654 | 0.668 | 0.668 | 0.634 |
| LGBM-S corrected, M = 10 | 0.7 | 0.663 | 0.654 | 0.673 | 0.67 | 0.632 |

## Part 2a: student-level paired comparison vs MICE-clip

| imputer | mean Δ single-student AUROC | pairs better | paired p (30 pairs) |
|---|---|---|---|
| MissForest | +0.0050 | 17/30 | 0.225 |
| LGBM mean (no sampling) | -0.0071 | 10/30 | 0.061 |
| LGBM-S, M = 1 | -0.0068 | 13/30 | 0.271 |
| LGBM-S, M = 5 | +0.0025 | 16/30 | 0.595 |
| LGBM-S, M = 10 | +0.0055 | 18/30 | 0.234 |
| MICE posterior, M = 1 | -0.0544 | 2/30 | 0.000 |
| MICE posterior, M = 5 | -0.0110 | 11/30 | 0.065 |
| MICE posterior, M = 10 | -0.0029 | 13/30 | 0.610 |
| LGBM-S corrected, M = 1 | -0.0118 | 12/30 | 0.054 |
| LGBM-S corrected, M = 5 | +0.0022 | 17/30 | 0.642 |
| LGBM-S corrected, M = 10 | +0.0038 | 18/30 | 0.436 |

stage-11 consistency (miceclip): max |Δ val AUROC| per (student, seed) = 0.00e+00

stage-11 consistency (missforest): max |Δ val AUROC| per (student, seed) = 0.00e+00

## Label-free check: RMSE on 10 % hidden observed numeric training cells (seeds 0-2)

| imputer | mean | std |
|---|---|---|
| miceclip | 0.0965 | 0.0148 |
| missforest | 0.0819 | 0.0129 |
| lgbmmean | 0.1054 | 0.0033 |
| lgbms draw 0 | 0.1094 | 0.006 |
| lgbms mean of 10 draws | 0.1039 | 0.0027 |
| lgbms-corrected draw 0 | 0.1152 | 0.0107 |
| lgbms-corrected mean of 10 draws | 0.103 | 0.0024 |
| micepost draw 0 | 0.1267 | 0.0051 |
| micepost mean of 10 draws | 0.0926 | 0.0085 |
| lgbms sd across draws | 0.0183 | 0.0014 |
| lgbms-corrected sd across draws | 0.0343 | 0.0019 |
| lgbms sd across draws, really missing cells | 0.1162 | 0.0097 |
| lgbms-corrected sd across draws, really missing cells | 0.179 | 0.0084 |
| micepost sd across draws, really missing cells | 0.2541 | 0.0226 |
| micepost sd across draws | 0.078 | 0.0025 |

## Part 2b: TabDiff generators, ensemble of the 6 students

| variant | ensemble val AUROC | val acc | seeds up vs baseline | Δ vs none | paired p vs none | seeds > none |
|---|---|---|---|---|---|---|
| none | 0.675 ± 0.021 | 0.616 ± 0.017 | 4/5 | — | — | — |
| augmask|gen|x1 | 0.662 ± 0.016 | 0.608 ± 0.015 | 4/5 | -0.013 | 0.10 | 1/5 |
| augmask|gen|x5 | 0.651 ± 0.025 | 0.599 ± 0.034 | 4/5 | -0.024 | 0.10 | 1/5 |
| augmask|teacher|x1 | 0.670 ± 0.022 | 0.614 ± 0.027 | 4/5 | -0.005 | 0.05 | 1/5 |
| augmask|teacher|x5 | 0.676 ± 0.026 | 0.616 ± 0.024 | 4/5 | +0.002 | 0.75 | 3/5 |
| noaug|gen|x1 | 0.663 ± 0.026 | 0.606 ± 0.017 | 4/5 | -0.012 | 0.22 | 2/5 |
| noaug|gen|x5 | 0.659 ± 0.032 | 0.608 ± 0.015 | 5/5 | -0.016 | 0.28 | 2/5 |
| noaug|teacher|x1 | 0.673 ± 0.026 | 0.615 ± 0.018 | 4/5 | -0.002 | 0.67 | 2/5 |
| noaug|teacher|x5 | 0.676 ± 0.026 | 0.629 ± 0.029 | 5/5 | +0.001 | 0.85 | 3/5 |

## Part 2b: generator checks (mean over seeds)

| index | augmask | noaug |
|---|---|---|
| mean_abs_diff_of_col_means | 0.019 | 0.022 |
| median_sd_ratio | 1.018 | 0.993 |
| dcr_syn_median | 1.758 | 1.742 |
| dcr_val_median | 0.778 | 0.778 |
| dcr_train_loo_median | 0.744 | 0.744 |
| share_syn_closer_than_val_median | 0.001 | 0.0 |
| nan_rows | 0.0 | 0.0 |
| train_sec | 1765.185 | 1765.202 |
| gen_p_asd | 0.477 | 0.471 |
| real_p_asd | 0.496 | 0.496 |
