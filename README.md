# AI in Healthcare: Field Lab Thesis (Nova SBE)

Code behind the thesis *Artificial Intelligence Triage for Intracranial Hemorrhage: When It Saves Time and Who Pays for It* (Ana Rita Rodrigues dos Reis, Fernanda Solms-Rödelheim und Assenheim, Miguel Cardoso Teixeira, Nick Christopher Hammerschmid and Oliver William Alexander Mourant). Team project for the Nova SBE Business Analytics Field Lab (September to December 2026), supervised by Prof. Yufei Shen. The thesis asks when AI triage of head CT gets patients with a brain bleed diagnosed sooner (RQ1), and what it costs the other patients waiting in the same queue (RQ2).

## Main results

| Step | Notebooks | Result |
|---|---|---|
| Detect the bleed | 02, 03, 04, 04b, 05 | A ResNet-50 reaches an AUROC of 0.972 on the RSNA test set; two density baselines reach 0.615 and 0.781 |
| Take the model to a new site | 03, 03b | AUROC 0.952 on CQ500, but with the same threshold the sensitivity falls from 89.6 to 83.9%; a threshold set on 100 labeled local exams with 42 bleeds (about 420 consecutive exams at 10% prevalence) brings it close to 90% again |
| Try general-purpose language models | 06, 06b | Gemma misses two of every three bleeds (sensitivity 34.0%, zero-shot); Qwen flags most exams (specificity 29.3%) |
| Simulate the reading queue | 07 | With one busy radiologist, the CNN brings bleeds forward by 57.8 minutes and delays the other exams by 6.4; with two radiologists at all hours it gains 0.7 |

The notebooks hold the outputs of the final Kaggle runs, and 02 to 07 open with their main results.

## Repo structure

```
.
├── data/
│   ├── raw/            # original, untouched data (never edit these files), gitignored
│   └── processed/      # cleaned/engineered data ready for modeling, gitignored
├── notebooks/
│   ├── 01_eda.ipynb                 # exploratory data analysis
│   ├── 02_data_preparation.ipynb    # exam sample, patient-level split, CT images, CQ500
│   ├── 03_train_and_evaluate.ipynb  # detection model, exam-level flag, results
│   ├── 03b_local_recalibration.ipynb # threshold set on a new hospital's own exams (CQ500)
│   ├── 04_simple_baseline.ipynb     # blood-density baseline against the CNN
│   ├── 04b_histogram_baseline.ipynb # density-histogram baseline against the CNN
│   ├── 05_explainability.ipynb      # Grad-CAM heat maps, pointing game on CQ500
│   ├── 06_llm_benchmark.ipynb       # an open multimodal LLM on the same exams
│   ├── 06b_qwen_benchmark.ipynb     # a second open LLM, Qwen3-VL, on the same exams
│   └── 07_queue_simulation.ipynb    # reading-queue simulation and cost-benefit
├── reports/            # figures, exported EDA summaries, writeups
├── results/
│   └── 04_ablation/    # variants B2 to B5 of the density rule (thesis Appendix D)
├── presentation/       # final video/slides deliverable
├── tests/              # notebooks 02 to 07 run on synthetic data (see Tests)
├── .github/workflows/  # lint and the notebook test on every push and pull request
├── LICENSE
├── requirements.txt
└── .gitignore
```

Raw and processed data are **not** committed to GitHub (see `.gitignore`): the dataset is too large and its terms do not allow redistribution. The notebooks read the data on Kaggle (see How to reproduce the results).

## Getting started

```bash
git clone https://github.com/OliverMourant/ai-in-healthcare-fieldlab.git
cd ai-in-healthcare-fieldlab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The notebooks run on Kaggle, where the data are. Locally they can be read with their outputs and tested on synthetic data (see Tests).

## Analysis notebooks

Run in order; all settings are in the code cell that starts with `# Settings`. On Kaggle, add the output of each earlier notebook a notebook reads as an input (Add Input, Notebook Output).

| Notebook | Kaggle session | What it does | Main outputs |
|---|---|---|---|
| `02_data_preparation.ipynb` | CPU | Exam labels; 6,000-exam sample split 70/15/15 by patient; each slice converted to a 256 x 256 image with brain, subdural and bone windows; leakage checks; CQ500 prepared the same way | images and tables in `/kaggle/working/prepared`, `summary.json` with sizes and times |
| `03_train_and_evaluate.ipynb` | GPU T4 x2, input = output of 02 | ResNet-50 slice classifier; exam score = mean of the k highest slice scores; yes/no flag with thresholds fixed on validation; on the RSNA test set and CQ500: AUROC, sensitivity and specificity with patient-level bootstrap intervals; PPV, NPV and share flagged, also at 5 to 15% prevalence | result tables, ROC figure, `exam_predictions_*.csv` and `operating_points.csv` for the LLM comparison and the simulation, `summary.json` with compute times |
| `03b_local_recalibration.ipynb` | CPU, inputs = outputs of 02 and 03 | Threshold transfer: CQ500 split many times into n local exams and the rest; threshold set on the local exams with 03's rule and with the conformal rule (unbiased for few bleeds) against the RSNA threshold, on the same exams | `repeats.csv`, `summary_by_size.csv`, `local_recalibration.png` |
| `04_simple_baseline.ipynb` | CPU, inputs = outputs of 02 and 03 | Density rule: share of brain pixels with the density of fresh blood per slice, two exam features, logistic regression on the training exams; same threshold rule, results and prevalence figures as 03; comparison with the CNN on the same exams | `baseline_operating_points.csv`, `exam_predictions_baseline_*.csv`, `comparison_with_cnn.csv`, `false_positive_slices.png`, `false_negative_slices.png`, `summary.json` |
| `04b_histogram_baseline.ipynb` | CPU, inputs = outputs of 02 and 03 | Notebook 04 with the density histogram of each exam (40 features) and gradient boosting; this is the baseline in the simulation | the files of 04 |
| `05_explainability.ipynb` | GPU T4 (CPU works, slower), inputs = outputs of 02 and 03, optionally the BHX boxes (PhysioNet) | Grad-CAM heat maps for true positives, false negatives and false positives on test and CQ500; with BHX, share of slices where the heat map peak falls inside a radiologist's box | `gradcam_test.png`, `gradcam_cq500.png`, `pointing_game.csv`, `pointing_game_by_box_source.csv`, `pointing_game_by_type.csv`, `pointing_game_by_size.csv`, `summary.json` |
| `06_llm_benchmark.ipynb` | GPU T4 x2, inputs = outputs of 02 and 03 and the model Gemma 4 | Gemma 4 E4B, an open-weight model, on the CQ500 exams of the CNN; one image of 12 slices per exam, zero-shot and few-shot, three runs; sensitivity, specificity, AUROC and calibration of the stated confidence against the CNN (McNemar), and the time per exam. A full run took 7.5 hours, within one Kaggle session. | `llm_answers.csv`, `llm_exam_predictions.csv`, `llm_results.csv`, `llm_operating_points.csv` for 07, `llm_mcnemar.csv`, `llm_time.csv`, `summary.json` |
| `06b_qwen_benchmark.ipynb` | GPU T4 x2, Internet on, inputs = outputs of 02 and 03 | Notebook 06 with a second open-weight model, Qwen3-VL-8B-Instruct (downloaded from Hugging Face, revision `0c351dd`), on the same 483 CQ500 exams with the same prompt and measures; zero-shot only, one run per exam with greedy decoding. The run of 23 November 2026 took 5.6 hours (41 seconds per answer). | the files of 06, in `/kaggle/working/llm` |
| `07_queue_simulation.ipynb` | CPU, inputs = outputs of 03 and 04b (optionally 06 and 06b) | SimPy simulation of the emergency head CT reading queue, first come first served against flag-first for each model and two literature reference tools; scenario grid over volume, staffing and prevalence; Erlang C check; minutes gained and lost per 1,000 scans | `confusion_matrices.csv` (counts, accuracy and balanced accuracy of every model's main flag), `scenario_results.csv`, `cost_benefit.csv`, `parameters.csv` with sources, figures, `summary.json` |

Data:

- **RSNA Brain CT Hemorrhage Dataset**, Copyright RSNA, 2019 (Flanders et al. 2020; non-commercial use): the [RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) competition on Kaggle.
- **CQ500** (Chilamkurthy et al. 2018; CC BY-NC-SA 4.0): scans and radiologists' reads from [headctstudy.qure.ai/dataset](http://headctstudy.qure.ai/dataset). The notebooks read a private Kaggle copy of it.
- **BHX** (Reis et al. 2020; CC BY-SA 4.0): [Brain Hemorrhage Extended, version 1.1](https://physionet.org/content/bhx-brain-bounding-box/1.1/) on PhysioNet. Notebook 05 reads a private Kaggle copy of file 2.

## Kaggle runs behind the thesis

Each notebook in `notebooks/` holds the outputs of the Kaggle version below. A Kaggle link without a version opens the latest version, which for notebooks 04 and 07 is a later run that the thesis does not use, so the links point to the exact version.

| Notebook | Kaggle notebook | Version | Run |
|---|---|---|---|
| `02_data_preparation` | [miguelteixeira1235/thesis-02-data-preparation](https://www.kaggle.com/code/miguelteixeira1235/thesis-02-data-preparation?scriptVersionId=367826387) | 7 | 9 November 2026 |
| `03_train_and_evaluate` | [miguelteixeira1235/thesis-03-train-and-evaluate](https://www.kaggle.com/code/miguelteixeira1235/thesis-03-train-and-evaluate?scriptVersionId=367919651) | 2 | 10 November 2026 |
| `03b_local_recalibration` | [miguelteixeira1235/thesis-03b-local-recalibration](https://www.kaggle.com/code/miguelteixeira1235/thesis-03b-local-recalibration?scriptVersionId=368472738) | 1 | 11 November 2026 |
| `04_simple_baseline` | [miguelteixeira1235/thesis-04-simple-baseline](https://www.kaggle.com/code/miguelteixeira1235/thesis-04-simple-baseline?scriptVersionId=371492892) | 13 | 19 November 2026 |
| `04b_histogram_baseline` | [miguelteixeira1235/thesis-04-simple-baseline](https://www.kaggle.com/code/miguelteixeira1235/thesis-04-simple-baseline?scriptVersionId=371504291) | 14 | 19 November 2026 |
| `05_explainability` | [miguelteixeira1235/thesis-05-explainability](https://www.kaggle.com/code/miguelteixeira1235/thesis-05-explainability?scriptVersionId=368475321) | 2 | 11 November 2026 |
| `06_llm_benchmark` | [miguelteixeira1235/thesis-06-llm-benchmark](https://www.kaggle.com/code/miguelteixeira1235/thesis-06-llm-benchmark?scriptVersionId=368476556) | 2 | 11 November 2026 |
| `06b_qwen_benchmark` | [nickhammerschmid/thesis-06b-qwen-benchmark](https://www.kaggle.com/code/nickhammerschmid/thesis-06b-qwen-benchmark?scriptVersionId=372764548) | 4 | 23 November 2026 |
| `07_queue_simulation` | [miguelteixeira1235/thesis-07-queue-simulation](https://www.kaggle.com/code/miguelteixeira1235/thesis-07-queue-simulation?scriptVersionId=374492047) | 6 | 26 November 2026 |

Notebooks 04 and 04b are two versions of the same Kaggle notebook: version 13 runs the density rule and version 14 the histogram model. Notebook 01 (exploratory analysis) ran in Oliver Mourant's Kaggle account. The Kaggle notebooks are private, because their outputs contain the converted RSNA and CQ500 images; they read the RSNA competition data, the team's private CQ500 dataset (`nickhammerschmid/cq500-ct-head`) and the BHX boxes (`miguelteixeira1235/bhx-brain-bounding-box`).

## How to reproduce the results

1. **Kaggle account.** Verify the phone number (needed for GPU and Internet) and accept the rules of the RSNA Intracranial Hemorrhage Detection competition, otherwise its data cannot be added to a notebook.
2. **Data.** The RSNA data come from the competition. CQ500 is the team's private Kaggle dataset: `reads.csv` at the top and the scans as uncompressed tar archives (`cq500_part_aa.tardata` and on) holding one zip per scan; notebook 02 reads them in place. BHX is `2_Extrapolation_to_All_Series.csv` from PhysioNet (version 1.1), uploaded as a private dataset (optional, used by 05).
3. **Run in order**, each with Save Version, Save & Run All, and each earlier output added as an input (Add Input, Notebook Output): 02 (CPU), 03 (GPU T4 x2), 03b (CPU), 04 (CPU), 04b (CPU), 05 (GPU T4), 06 (GPU T4 x2, with the model Gemma 4 added as an input), 06b (GPU T4 x2, Internet on to download the model), 07 (CPU).
4. **Nothing to change in the code.** Each notebook finds its inputs by file name, keeps its settings in the cell that starts with `# Settings`, and writes `summary.json` with the minutes it used. Every modeling choice (epoch, k, thresholds, calibration) is made on the validation set. The CNN variants of Appendix A were also compared on the test sets, but none was adopted, so the reported results do not depend on that comparison.
5. **Keep everything private.** The RSNA and CQ500 terms do not allow redistributing the data, and the outputs contain images.

## Tests

`tests/smoke_test.py` runs notebooks 02 to 07 (with 03b, 04b and 06b) on a small synthetic data set (`tests/make_synthetic.py`) with a tiny model, one epoch and a stub instead of the LLM. It checks that every cell runs, not the results. GitHub runs it on every push and pull request (`.github/workflows/lint.yml`, job `notebooks`, about 15 minutes); a red cross on a pull request means a notebook fails. To run it locally:

```bash
pip install -r requirements.txt nbconvert ipykernel
python tests/smoke_test.py
```

A new setting or notebook only needs a line in the smoke test if the default values do not exercise it (for example a switch that is off by default).
