# AI in Healthcare — Field Lab Thesis (Nova SBE)

Team project for the Nova SBE Business Analytics Field Lab (Sept–Dec 2026), supervised by Prof. Yufei Shen. Five team members, one shared dataset, one shared outcome, five distinct analysis/modelling roles.

## Repo structure

```
.
├── data/
│   ├── raw/            # original, untouched data (never edit these files) — gitignored
│   └── processed/      # cleaned/engineered data ready for modelling — gitignored
├── notebooks/
│   └── 01_eda.ipynb    # exploratory data analysis
├── src/                # reusable Python code (data loading, preprocessing, models)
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

## Team roles

| Member | Role |
|---|---|
| Oliver | GitHub/repo setup, EDA, CNN compute troubleshooting |
| … | … |

## Status

See the team's shared proposal docs for the current topic/dataset decision. Update this section once finalised.
