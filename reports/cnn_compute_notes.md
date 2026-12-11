# Compute notes

Measured compute of the final Kaggle runs behind the thesis results, read from the `summary.json` of each notebook. The minutes run from the start of the session to its last cell; the Kaggle log of each run ends up to 1.5 minutes later. All runs used Kaggle's free tier: CPU sessions (4 CPUs where `summary.json` records them) and GPU sessions with two NVIDIA T4 GPUs (Kaggle's "GPU T4 x2").

| Notebook | Session | Minutes | Main steps (minutes) |
|---|---|---|---|
| 02 Data preparation | CPU, 4 CPUs | 65.2 | read the DICOM headers 27.2, convert the RSNA slices 28.6 (121 slices per second), prepare CQ500 9.4 |
| 03 Train and evaluate (CNN) | GPU T4 x2 | 80.0 | training 72.1: 5 epochs of 12.6 minutes on 144,816 training slices (197 images per second), peak GPU memory 2.3 GB |
| 03b Local recalibration | CPU | 0.5 | from the Kaggle log (03b writes no `summary.json`) |
| 04 Simple baseline (version 13) | CPU, 4 CPUs | 10.4 | mostly reading the slices |
| 04b Histogram baseline (version 14) | CPU, 4 CPUs | 9.8 | slice values 9.1, model fit 0.1 |
| 05 Explainability | GPU T4 x2 | 2.8 | figures 0.8 |
| 06 LLM benchmark, Gemma 4 E4B (run of 11 November 2026) | GPU T4 x2 | 448.1 | 2,898 answers in 445.5: 5.4 seconds per zero-shot answer, 12.9 per few-shot answer |
| 06b LLM benchmark, Qwen3-VL-8B-Instruct (run of 23 November 2026) | GPU T4 x2 | 334.8 | 483 zero-shot answers in 332.5: 41.0 seconds per answer |
| 07 Queue simulation, with 04b, 06 and 06b (run of 26 November 2026) | CPU, 4 CPUs | 10.3 | scenario grid 4.8, accuracy map 3.2, occupancy map 0.7 |

**The CNN.** Training takes 72.1 of the 80.0 minutes of notebook 03. Once trained, the CNN reads one exam in 0.165 seconds on the same GPUs, including image loading, against 5.4 to 41.0 seconds per answer for the two LLMs on the CQ500 exams.

**Runs of notebooks 04 and 04b.** Both are versions of the Kaggle notebook `thesis-04-simple-baseline`: version 13 is the density rule of 04 and version 14 the histogram model of 04b, which notebook 07 reads. An earlier version of the code, which reads the slices more slowly, gives the same density-rule predictions in 78.5 minutes (version 12) and 51.8 minutes (version 15). Kaggle attaches the latest version of a notebook, so a new run of 07 needs the output of 04b to be the latest one.
