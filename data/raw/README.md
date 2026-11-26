# Expected raw data layout

Update this once the team's dataset is finalized. Typical layout for an image-classification clinical dataset (e.g. ICH/CT):

```
data/raw/
├── metadata.csv        # one row per study/scan: id, label, patient covariates
└── images/
    ├── <id_1>.png
    ├── <id_2>.png
    └── ...
```

If using a tabular-only dataset (e.g. NACC), just `metadata.csv` (or the NACC export files) is needed — drop them here directly.

Nothing in this folder is committed to git except this README — keep the actual files local (or synced via each teammate's own download from the source, e.g. Kaggle/PhysioNet/NACC DUA).
