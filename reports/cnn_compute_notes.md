# Compute notes

Measured compute of the final Kaggle runs behind the thesis results, read from the `summary.json` of each notebook. The minutes run from the start of the session to its last cell; the Kaggle log of each run ends up to 1.5 minutes later. All runs used Kaggle's free tier: CPU sessions (4 CPUs where `summary.json` records them) and GPU sessions with two NVIDIA T4 GPUs (Kaggle's "GPU T4 x2").

| Notebook | Session | Minutes | Main steps (minutes) |
|---|---|---|---|
| 02 Data preparation | CPU, 4 CPUs | 65.2 | read the DICOM headers 27.2, convert the RSNA slices 28.6 (121 slices per second), prepare CQ500 9.4 |
| 03 Train and evaluate (CNN) | GPU T4 x2 | 80.0 | training 72.1: 5 epochs of 12.6 minutes on 144,816 training slices (197 images per second), peak GPU memory 2.3 GB |
| 03b Local recalibration | CPU | 0.5 | from the Kaggle log (03b writes no `summary.json`) |
| 04 Simple baseline | CPU, 4 CPUs | 78.5 | slice values 77.9, model fit 0.1 |
| 05 Explainability | GPU T4 x2 | 2.8 | figures 0.8 |
| 06 LLM benchmark, Gemma 4 E4B (run of 11 November 2026) | GPU T4 x2 | 448.1 | 2,898 answers in 445.5: 5.5 seconds per zero-shot answer, 12.9 per few-shot answer |
| 06b LLM benchmark, Qwen3-VL-8B-Instruct (run of 23 November 2026) | GPU T4 x2 | 334.8 | 483 zero-shot answers in 332.5: 41.0 seconds per answer |
| 07 Queue simulation, with 06b (run of 29 November 2026) | CPU, 4 CPUs | 9.1 | scenario grid 4.3, accuracy map 2.7, occupancy map 0.6 |

**The CNN.** Training takes 72.1 of the 80.0 minutes of notebook 03. Once trained, the CNN reads one exam in 0.165 seconds on the same GPUs, including image loading, against 5.5 to 41.0 seconds per answer for the two LLMs on the CQ500 exams.

**Other runs of notebook 04.** The baseline above is version 12 of the Kaggle notebook `thesis-04-simple-baseline`. With the code of the branch `fernanda/04-brain-mask` (not yet on main), which reads the slices faster, the same baseline took 10.4 minutes (version 13, identical prediction files), and its histogram and gradient boosting variant 9.8 minutes (version 14). Version 15, run on 28 November 2026 with the code of main, reproduces the prediction files of version 12 byte for byte in 51.8 minutes; it is the latest version, so it is the one notebook 07 attaches.
