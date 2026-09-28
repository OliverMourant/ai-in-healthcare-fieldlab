"""Generates notebooks/01_eda.ipynb. Run once: python scripts/build_eda_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# EDA — AI in Healthcare Field Lab

Fill in the dataset name/source once the team has finalised it. This notebook covers:

1. Loading metadata + a look at raw files
2. Target/outcome distribution (class balance — usually imbalanced in clinical data)
3. Missingness and data quality
4. Feature distributions and correlations (tabular covariates)
5. Image-specific checks (if applicable): dimensions, intensity, sample grid, class-conditional examples
6. Train/val/test split sanity checks (no patient leakage across splits)
7. Takeaways to feed into modelling""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")
DATA_DIR = Path("../data/raw")
METADATA_PATH = DATA_DIR / "metadata.csv"  # TODO: update filename once dataset is finalised
""")

md("## 1. Load metadata")

code("""df = pd.read_csv(METADATA_PATH)
print(df.shape)
df.head()""")

code("""df.info()""")

md("## 2. Target distribution\n\nClinical prediction targets (AKI, ICH, MCI conversion, claim denial, etc.) are usually imbalanced — check this before choosing metrics/model strategy.")

code("""TARGET_COL = "label"  # TODO: set to the actual outcome column name

counts = df[TARGET_COL].value_counts(dropna=False)
pct = df[TARGET_COL].value_counts(normalize=True, dropna=False) * 100

print(counts)
print(pct.round(1))

fig, ax = plt.subplots(figsize=(5, 4))
counts.plot(kind="bar", ax=ax)
ax.set_title("Target class distribution")
ax.set_xlabel(TARGET_COL)
ax.set_ylabel("count")
plt.tight_layout()
plt.show()""")

md("## 3. Missingness")

code("""missing = df.isna().mean().sort_values(ascending=False) * 100
missing = missing[missing > 0]
missing""")

code("""if len(missing):
    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(missing))))
    missing.plot(kind="barh", ax=ax)
    ax.set_xlabel("% missing")
    plt.tight_layout()
    plt.show()
else:
    print("No missing values in metadata.")""")

md("## 4. Feature distributions (tabular covariates)\n\nAdjust the column lists below once metadata is loaded.")

code("""numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print("numeric:", numeric_cols)
print("categorical:", categorical_cols)""")

code("""df[numeric_cols].hist(figsize=(12, 8), bins=30)
plt.tight_layout()
plt.show()""")

code("""corr = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, cmap="vlag", center=0, annot=False, ax=ax)
ax.set_title("Correlation matrix")
plt.tight_layout()
plt.show()""")

md("""## 5. Image-specific EDA (skip if the dataset is tabular-only, e.g. NACC)

Do this on a **sample** first — don't loop over the full image set until you know dimensions/format are consistent, especially if compute/RAM is tight (see `reports/cnn_compute_notes.md`).""")

code("""from PIL import Image
import random

IMAGE_DIR = DATA_DIR / "images"  # TODO: update once dataset is finalised
sample_paths = list(IMAGE_DIR.glob("*"))[:200]  # sample, not the full set
print(f"{len(sample_paths)} sampled files (directory may hold many more)")

sizes = []
modes = []
for p in sample_paths:
    with Image.open(p) as im:
        sizes.append(im.size)
        modes.append(im.mode)

sizes_df = pd.DataFrame(sizes, columns=["width", "height"])
print(sizes_df.describe())
print(pd.Series(modes).value_counts())""")

code("""# Visual sample grid, stratified by class if labels are available
sample = df.sample(min(16, len(df)), random_state=42)

fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for ax, (_, row) in zip(axes.flat, sample.iterrows()):
    try:
        img_path = IMAGE_DIR / f"{row['id']}.png"  # TODO: adjust filename pattern
        with Image.open(img_path) as im:
            ax.imshow(im, cmap="gray")
        ax.set_title(str(row[TARGET_COL]), fontsize=9)
    except Exception as e:
        ax.set_title("load error", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()""")

md("## 6. Split sanity checks\n\nMake sure a train/val/test split doesn't leak the same patient/study across splits (common issue in clinical imaging data with repeat scans).")

code("""ID_COL = "patient_id"  # TODO: set to whatever uniquely identifies a patient, if different from row id
if ID_COL in df.columns:
    print("unique rows:", len(df))
    print("unique patients:", df[ID_COL].nunique())
    dupes = df[ID_COL].value_counts()
    print("patients with >1 record:", (dupes > 1).sum())
else:
    print(f"No '{ID_COL}' column — confirm whether each row is already one patient.")""")

md("""## 7. Takeaways

- Class balance: _fill in_
- Key missingness issues: _fill in_
- Features likely useful vs. noisy: _fill in_
- Image quality/consistency issues found: _fill in_
- Split strategy decision (e.g. group by patient, stratify by class): _fill in_
- Open questions for the team / supervisor: _fill in_""")

nb["cells"] = cells
import os
os.makedirs("../notebooks", exist_ok=True) if False else None

with open("notebooks/01_eda.ipynb", "w") as f:
    nbf.write(nb, f)

print("wrote notebooks/01_eda.ipynb")
