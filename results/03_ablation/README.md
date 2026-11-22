# Notebook 03 ablation

One change per version, chosen on validation; every other setting as in v1. Only small result files are kept (no checkpoints, figures or exam-level predictions).

| Run | Kaggle version | Change | AUROC test (95% CI) | AUROC CQ500 (95% CI) | Sens. / spec. test | Sens. / spec. CQ500 |
|---|---|---|---|---|---|---|
| v1_baseline | Miguel, Kaggle Version 1 | Baseline: 5 epochs, 2D input, no TTA | 0.973 (0.961 to 0.983) | 0.950 (0.930 to 0.968) | 0.885 / 0.976 | 0.834 / 0.922 |
| v3_tta | Nick, Kaggle Version 2 | v1 + test-time augmentation (horizontal flip) | 0.973 (0.961 to 0.983) | 0.944 (0.922 to 0.963) | 0.893 / 0.976 | 0.824 / 0.926 |
| v4_25d_tta | Nick, Kaggle Version 3 | v3 + 2.5D input (one neighbouring slice on each side), 4 epochs | 0.970 (0.958 to 0.981) | 0.947 (0.926 to 0.965) | 0.909 / 0.951 | 0.834 / 0.898 |

Sensitivity and specificity at the main rule (sensitivity 90%, threshold set on RSNA validation).

**v2 (Nick, Kaggle Version 1, 12 epochs)** failed after 1 h 42 min with a DataLoader worker error (`_shutdown_workers`); fixed with `persistent_workers`. Validation loss rose after epoch 5, so the longer run was not repeated.

**Result.** No change improves measurably on v1: all differences lie inside the confidence intervals, so the v1 configuration was kept. The 2.5D input roughly halved training throughput (102 vs. 193 images per second; 24 vs. 13 minutes per epoch), so v4 was trained for 4 epochs to stay within Kaggle's time limit. After the CQ500 preparation was corrected in notebook 02, the model was retrained with the v1 configuration (notebook 03, Kaggle version 2); this final model is the one used by notebooks 03b to 07.
