# AI in Healthcare — Field Lab Thesis (Nova SBE)

Team project for the Nova SBE Business Analytics Field Lab (Sept–Dec 2026), supervised by Prof. Yufei Shen. Five team members, one shared dataset, one shared outcome, five distinct analysis/modelling roles.

## Start here if you're picking this project up (including a new Cowork/Claude session)

**Read `PROGRESS.md` in this folder first**, before doing anything else. It's a dated log of what's been done, what's still open, and where things currently stand, kept up to date at the end of every work session. It is **not** committed to GitHub (it's in `.gitignore`, it's a local working log, not a deliverable), so it only exists on this machine, meaning it's the one place that stays continuous across different chat sessions even though each one starts with no memory of the others.

If you're a Claude/Cowork session reading this: open and read `PROGRESS.md` before suggesting next steps or re-deriving context the user has already established.

## Repo structure

```
.
├── PROGRESS.md         # dated work log — read this first, not committed to git
├── data/
│   ├── raw/            # original, untouched data (never edit these files) — gitignored
│   └── processed/      # cleaned/engineered data ready for modelling — gitignored
├── notebooks/
│   └── 01_eda.ipynb    # exploratory data analysis (placeholder — real EDA is happening in a Kaggle notebook, see PROGRESS.md)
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
| Oliver | |
| … | … |

## Status

Topic and dataset are confirmed with Professor Shen: RSNA 2019 Brain CT Haemorrhage detection, on Kaggle. Full current status, including exactly where the EDA and compute pilot stand, lives in `PROGRESS.md`, not here, so this file doesn't go stale.
