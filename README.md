# AI in Healthcare: Field Lab Thesis (Nova SBE)

Team project for the Nova SBE Business Analytics Field Lab (September to December 2026), supervised by Prof. Yufei Shen. Five team members, one shared dataset, one shared outcome, five distinct analysis/modelling roles.

## Repo structure

```
.
├── data/
│   ├── raw/            # original, untouched data (never edit these files), gitignored
│   └── processed/      # cleaned/engineered data ready for modelling, gitignored
├── notebooks/
│   ├── 01_eda.ipynb                 # exploratory data analysis
│   ├── 02_data_preparation.ipynb    # exam sample, patient-level split, CT images, CQ500
│   ├── 03_train_and_evaluate.ipynb  # detection model, exam-level flag, results
│   ├── 03b_local_recalibration.ipynb # threshold set on a new hospital's own exams (CQ500)
│   ├── 04_simple_baseline.ipynb     # blood-density baseline against the CNN
│   ├── 05_explainability.ipynb      # Grad-CAM heat maps, pointing game on CQ500
│   ├── 06_llm_benchmark.ipynb       # an open multimodal LLM on the same exams
│   ├── 06b_qwen_benchmark.ipynb     # a second open LLM, Qwen3-VL, on the same exams
│   └── 07_queue_simulation.ipynb    # reading-queue simulation and cost-benefit
├── reports/            # figures, exported EDA summaries, writeups
├── presentation/       # final video/slides deliverable
├── tests/              # notebooks 02 to 07 run on synthetic data (see Tests)
├── .github/workflows/  # lint and the notebook test on every push and pull request
├── LICENSE
├── requirements.txt
└── .gitignore
```

Raw and processed data are **not** committed to GitHub (see `.gitignore`): the dataset is too large and, depending on the source (e.g. NACC, PhysioNet), may carry a Data Use Agreement that forbids redistribution. Each teammate keeps a local copy in `data/raw/` and the repo only tracks code + outputs.

## Getting started

```bash
git clone <your-repo-url>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Drop the dataset into `data/raw/` (see `data/raw/README.md` for the expected layout), then open `notebooks/01_eda.ipynb`.

## Analysis notebooks

Run in order; all settings are in the code cell that starts with `# Settings`. On Kaggle, add the output of each earlier notebook a notebook reads as an input (Add Input, Notebook Output).

| Notebook | Kaggle session | What it does | Main outputs |
|---|---|---|---|
| `02_data_preparation.ipynb` | CPU | Exam labels; 6,000-exam sample split 70/15/15 by patient; each slice converted to a 256 x 256 image with brain, subdural and bone windows; leakage checks; CQ500 prepared the same way | images and tables in `/kaggle/working/prepared`, `summary.json` with sizes and times |
| `03_train_and_evaluate.ipynb` | GPU T4 x2, input = output of 02 | ResNet-50 slice classifier; exam score = mean of the k highest slice scores; yes/no flag with thresholds fixed on validation; on the RSNA test set and CQ500: AUROC, sensitivity and specificity with patient-level bootstrap intervals; PPV, NPV and share flagged, also at 5 to 15% prevalence | result tables, ROC figure, `exam_predictions_*.csv` and `operating_points.csv` for the LLM comparison and the simulation, `summary.json` with compute times |
| `03b_local_recalibration.ipynb` | CPU, inputs = outputs of 02 and 03 | SRQ1 threshold transfer: CQ500 split many times into n local exams and the rest; threshold set on the local exams with 03's rule and with the conformal rule (unbiased for few bleeds) against the RSNA threshold, on the same exams | `repeats.csv`, `summary_by_size.csv`, `local_recalibration.png` |
| `04_simple_baseline.ipynb` | CPU, inputs = outputs of 02 and 03 | SRQ1 baseline: share of brain pixels with the density of fresh blood per slice, two exam features, logistic regression on the training exams; same threshold rule, results and prevalence figures as 03; comparison with the CNN on the same exams | `baseline_operating_points.csv`, `exam_predictions_baseline_*.csv`, `comparison_with_cnn.csv`, `false_positive_slices.png`, `false_negative_slices.png`, `summary.json` |
| `05_explainability.ipynb` | GPU T4 (CPU works, slower), inputs = outputs of 02 and 03, optionally the BHX boxes (PhysioNet) | Grad-CAM heat maps for true positives, false negatives and false positives on test and CQ500; with BHX, share of slices where the heat map peak falls inside a radiologist's box | `gradcam_test.png`, `gradcam_cq500.png`, `pointing_game.csv`, `pointing_game_by_box_source.csv`, `pointing_game_by_type.csv`, `pointing_game_by_size.csv`, `summary.json` |
| `06_llm_benchmark.ipynb` | GPU T4 x2, inputs = outputs of 02 and 03 and the model Gemma 4 | SRQ2: Gemma 4 E4B, an open-weight model, on the CQ500 exams of the CNN; one image of 12 slices per exam, zero-shot and few-shot, three runs; sensitivity, specificity, AUROC and calibration of the stated confidence against the CNN (McNemar), and the time per exam. A full run took 7.6 hours, within one Kaggle session. | `llm_answers.csv`, `llm_exam_predictions.csv`, `llm_results.csv`, `llm_operating_points.csv` for 07, `llm_mcnemar.csv`, `llm_time.csv`, `summary.json` |
| `06b_qwen_benchmark.ipynb` | GPU T4 x2, Internet on, inputs = outputs of 02 and 03 | SRQ2: notebook 06 with a second open-weight model, Qwen3-VL-8B-Instruct (downloaded from Hugging Face, revision `0c351dd`), on the same 483 CQ500 exams with the same prompt and measures; zero-shot only, one run per exam with greedy decoding. The run of 23 November 2026 took 5.6 hours (41 seconds per answer). | the files of 06, in `/kaggle/working/llm` |
| `07_queue_simulation.ipynb` | CPU, inputs = outputs of 03 and 04 (optionally 06 and 06b) | SRQ3: SimPy simulation of the emergency head CT reading queue, first come first served against flag-first for each model and two literature reference tools; scenario grid over volume, staffing and prevalence; Erlang C check; minutes gained and lost per 1,000 scans | `confusion_matrices.csv` (counts, accuracy and balanced accuracy of every model's main flag), `scenario_results.csv`, `cost_benefit.csv`, `parameters.csv` with sources, figures, `summary.json` |

Data: RSNA Brain CT Hemorrhage Dataset, Copyright RSNA, 2019 (Flanders et al. 2020; non-commercial use). CQ500: Chilamkurthy et al. 2018. BHX: Reis et al. 2020, PhysioNet (CC BY-SA 4.0).

## How to reproduce the results

1. **Kaggle account.** Verify the phone number (needed for GPU and Internet) and accept the rules of the RSNA Intracranial Hemorrhage Detection competition, otherwise its data cannot be added to a notebook.
2. **Data.** The RSNA data come from the competition. CQ500 is the team's private Kaggle dataset: `reads.csv` at the top and the scans as uncompressed tar archives (`cq500_part_aa.tardata` and on) holding one zip per scan; notebook 02 reads them in place. BHX is `2_Extrapolation_to_All_Series.csv` from PhysioNet (version 1.1), uploaded as a private dataset (optional, used by 05).
3. **Run in order**, each with Save Version, Save & Run All, and each earlier output added as an input (Add Input, Notebook Output): 02 (CPU), 03 (GPU T4 x2), 03b (CPU), 04 (CPU), 05 (GPU T4), 06 (GPU T4 x2, with the model Gemma 4 added as an input), 06b (GPU T4 x2, Internet on to download the model), 07 (CPU).
4. **Nothing to change in the code.** Each notebook finds its inputs by file name, keeps its settings in the cell that starts with `# Settings`, and writes `summary.json` with the minutes it used. Every modelling choice (epoch, k, thresholds, calibration) is made on the validation set; the test set and CQ500 are only reported.
5. **Keep everything private.** The RSNA and CQ500 terms do not allow redistributing the data, and the outputs contain images.

## Tests

`tests/smoke_test.py` runs notebooks 02 to 07 (with 03b and 06b) on a small synthetic data set (`tests/make_synthetic.py`) with a tiny model, one epoch and a stub instead of the LLM. It checks that every cell runs, not the results. GitHub runs it on every push and pull request (`.github/workflows/lint.yml`, job `notebooks`, about 15 minutes); a red cross on a pull request means a notebook fails. To run it locally:

```bash
pip install -r requirements.txt nbconvert ipykernel
python tests/smoke_test.py
```

A new setting or notebook only needs a line in the smoke test if the default values do not exercise it (for example a switch that is off by default).

## Team roles

| Member | Role |
|---|---|
| Oliver | GitHub/repo setup, EDA, CNN compute troubleshooting |
| … | … |

## Status

On 29 November 2026 (submission on 8 December 2026):

- Every analysis notebook has a final Kaggle run behind the thesis results; the minutes and hardware of each are in `reports/cnn_compute_notes.md`.
- Every notebook runs end to end on synthetic data on every push and pull request (`tests/smoke_test.py`).
- Not yet on main: the histogram and gradient boosting switches of notebook 04 (branch `fernanda/04-brain-mask`). Their run is version 14 of the Kaggle notebook `thesis-04-simple-baseline`. Version 15, the latest, runs the code of main again and reproduces the baseline reported in the thesis (version 12), so notebook 07 attaches the right one. Kaggle always attaches the latest version of a notebook, so a new run of 04 with other settings would change the baseline in 07.
