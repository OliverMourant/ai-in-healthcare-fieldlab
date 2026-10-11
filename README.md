# AI in Healthcare — Field Lab Thesis (Nova SBE)

Team project for the Nova SBE Business Analytics Field Lab (Sept–Dec 2026), supervised by Prof. Yufei Shen. Five team members, one shared dataset, one shared outcome, five distinct analysis/modelling roles.

## Repo structure

```
.
├── data/
│   ├── raw/            # original, untouched data (never edit these files) — gitignored
│   └── processed/      # cleaned/engineered data ready for modelling — gitignored
├── notebooks/
│   ├── 01_eda.ipynb                 # exploratory data analysis
│   ├── 02_data_preparation.ipynb    # exam sample, patient-level split, CT images, CQ500
│   └── 03_train_and_evaluate.ipynb  # detection model, exam-level flag, results
├── reports/            # figures, exported EDA summaries, writeups
├── presentation/       # final video/slides deliverable
├── .github/workflows/  # basic CI (lint/notebook-execution check)
├── LICENSE
├── requirements.txt
└── .gitignore
```

Raw and processed data are **not** committed to GitHub (see `.gitignore`) — the dataset is too large and, depending on the source (e.g. NACC, PhysioNet), may carry a Data Use Agreement that forbids redistribution. Each teammate keeps a local copy in `data/raw/` and the repo only tracks code + outputs.

## Getting started

```bash
git clone <your-repo-url>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Drop the dataset into `data/raw/` (see `data/raw/README.md` for the expected layout), then open `notebooks/01_eda.ipynb`.

## Detection model (SRQ1)

Two notebooks, run on Kaggle in order; all settings are in the first code cell of each.

| Notebook | Kaggle session | What it does | Main outputs |
|---|---|---|---|
| `02_data_preparation.ipynb` | CPU | Exam labels; 6,000-exam sample split 70/15/15 by patient; each slice converted to a 256 x 256 image with brain, subdural and bone windows; leakage checks; CQ500 prepared the same way | images and tables in `/kaggle/working/prepared`, `summary.json` with sizes and times |
| `03_train_and_evaluate.ipynb` | GPU T4 x2, input = output of 02 | ResNet-50 slice classifier; exam score = mean of the k highest slice scores; yes/no flag with thresholds fixed on validation; on the RSNA test set and CQ500: AUROC, sensitivity and specificity with patient-level bootstrap intervals; PPV, NPV and share flagged, also at 5 to 15% prevalence | result tables, ROC figure, `exam_predictions_*.csv` and `operating_points.csv` for the LLM comparison and the simulation, `summary.json` with compute times |

Data: RSNA Brain CT Hemorrhage Dataset, Copyright RSNA, 2019 (Flanders et al. 2020; non-commercial use). CQ500: Chilamkurthy et al. 2018.

## Team roles

| Member | Role |
|---|---|
| Oliver | GitHub/repo setup, EDA, CNN compute troubleshooting |
| … | … |

## Status

See the team's shared proposal docs for the current topic/dataset decision. Update this section once finalised.
