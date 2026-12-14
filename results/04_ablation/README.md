# Variants of the density rule (thesis Appendix D, Table D4)

The density rule B1 is notebook `04_simple_baseline.ipynb` with its default settings. Each variant below is the same notebook with the settings in its `# Settings` cell changed as shown; nothing else in the code changes. As in the CNN ablation, the variants were compared on the validation AUROC, and the test set and CQ500 were used only for reporting.

| Variant | Change from B1 | Settings in notebook 04 | AUROC validation | AUROC test (95% CI) | AUROC CQ500 (95% CI) | Coefficients (standardized features) |
|---|---|---|---|---|---|---|
| B1 (selected) | none | defaults: `FEATURES = ["top_k_mean", "max"]`, `MIN_BRAIN_FRACTION = 0.0`, `BONE_MARGIN = 0`, `LARGEST_REGION = False` | 0.614 | 0.615 (0.575 to 0.652) | 0.574 (0.521 to 0.623) | top-k -1.00, max +0.72 |
| B2 | minimum brain area: no value for slices whose brain area is below 25% of the largest brain area of the same exam | `MIN_BRAIN_FRACTION = 0.25` | 0.556 | 0.607 (0.568 to 0.646) | 0.591 (0.540 to 0.640) | top-k -1.05, max +0.71 |
| B3 | B2 + bone margin (pixels within 3 px of bone, above about 182 HU, left out) + only the largest connected region of brain pixels | `MIN_BRAIN_FRACTION = 0.25`, `BONE_MARGIN = 3`, `LARGEST_REGION = True` | 0.546 | 0.537 (0.498 to 0.576) | 0.549 (0.497 to 0.597) | top-k +0.23, max -0.42 |
| B4 | maximum feature only | `FEATURES = ["max"]` | 0.548 | 0.582 (0.543 to 0.619) | 0.544 (0.491 to 0.596) | max -0.16 |
| B5 | top-k mean feature only | `FEATURES = ["top_k_mean"]` | 0.582 | 0.606 (0.567 to 0.643) | 0.562 (0.508 to 0.611) | top-k -0.34 |

No variant improved on B1, so B1 is the density rule reported in the thesis (Section 4.1.6). The B1 row is the run stored in `notebooks/04_simple_baseline.ipynb` (Kaggle version 13 of `thesis-04-simple-baseline`); the histogram model B6 is `notebooks/04b_histogram_baseline.ipynb` (version 14). For B1 and B6, the sensitivity, specificity, PPV, NPV and share flagged at all four threshold rules are in the stored outputs of those notebooks.
