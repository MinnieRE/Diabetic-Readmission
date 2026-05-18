# Predicting Hospital Readmission in Diabetic Patients

**Advanced Machine Learning — Capstone Project**
**Author:** Minnie Zhou | **Date:** April 2026

---

## Project Overview

This project builds and evaluates a suite of supervised machine learning models
to predict whether a diabetic patient will be readmitted to hospital — and how soon —
using clinical data recorded at the time of discharge.

**Dataset:** Diabetes 130-US Hospitals 1999–2008 (Kaggle / UCI)
**Pathway:** Supervised Learning — Multi-class Classification
**Target:** `readmitted` → `NO` (0), `>30 days` (1), `<30 days` (2)

---

## Results Summary

| Model | Accuracy | Macro F1 | AUC (OvR) | F1 (<30 days) |
|---|---|---|---|---|
| Logistic Regression | 0.482 | 0.415 | 0.647 | 0.222 |
| **Random Forest** ✓ | **0.544** | **0.446** | 0.655 | 0.223 |
| XGBoost | 0.496 | 0.425 | **0.659** | 0.225 |
| LightGBM | 0.507 | 0.428 | 0.654 | 0.223 |
| LightGBM (Tuned) | 0.508 | 0.429 | 0.652 | 0.223 |

**Best model:** Random Forest (Macro F1 = 0.446, AUC = 0.655)

---

## Repository Structure

```
school claude/
├── proposal.pdf            # Proposal pitch (Beamer slides)
├── report.pdf              # Final 9-page project report
├── README.md               # This file
└── code files/
    ├── eda.py              # Exploratory data analysis + figures
    ├── pipeline.py         # Full ML pipeline: preprocessing, training, evaluation
    ├── requirements.txt    # Python dependencies
    ├── results_summary.json  # Auto-generated metrics from pipeline.py
    ├── proposal.tex        # Beamer LaTeX source for proposal
    ├── report.tex          # Article LaTeX source for final report
    └── figures/            # All generated figures (created by scripts)
        ├── fig_01_target_dist.png
        ├── fig_02_missing.png
        ├── fig_03_age_readmit.png
        ├── fig_04_time_in_hosp.png
        ├── fig_05_a1c.png
        ├── fig_06_correlation.png
        ├── fig_07_model_comparison.png
        ├── fig_08_confusion.png
        ├── fig_09_roc.png
        └── fig_10_feature_importance.png
```

---

## Setup & How to Run

### 1. Install dependencies
```bash
pip install -r "code files/requirements.txt"
```

### 2. Place the dataset
Download `diabetic_data.csv` from [Kaggle](https://www.kaggle.com/datasets/brandao/diabetes)
and update the `DATA_PATH` variable at the top of both `eda.py` and `pipeline.py`:
```python
DATA_PATH = "/path/to/diabetic_data.csv"
```

### 3. Run EDA
```bash
python3 "code files/eda.py"
```
Generates `figures/fig_01` through `figures/fig_06` and prints summary statistics.

### 4. Run the full ML pipeline
```bash
python3 "code files/pipeline.py"
```
Preprocesses data, trains all 4 models + tuned LightGBM, generates `figures/fig_07`
through `figures/fig_10`, saves `results_summary.json`, and prints the final
comparison table.

### 5. Compile the report (optional)
```bash
cd "code files"
pdflatex report.tex && pdflatex report.tex
```
Requires a LaTeX distribution (e.g. TeX Live or TinyTeX).

---

## Preprocessing Summary

| Step | Decision |
|---|---|
| Deduplication | Keep first encounter per patient → 71,518 rows |
| Dropped columns | `weight` (97% missing), `payer_code`, `medical_specialty` |
| Age | Ordinal integer (0–9) from decade bins |
| Medications (×23) | Ordinal: No=0, Steady=1, Up=2, Down=3 |
| ICD-9 diagnosis codes | Collapsed to 14 CCS disease categories → one-hot |
| Class imbalance | `class_weight='balanced'` + sample weights for XGBoost |
| Train / Test split | Stratified 80/20 → 57,212 train / 14,303 test |

---

## Key Findings

- **Prior inpatient admissions** (`number_inpatient`) is the single strongest predictor
  of readmission — past healthcare utilisation predicts future utilisation.
- **Discharge disposition** (where the patient goes after leaving) is highly informative.
- All models struggle with the `<30 days` class (~11% of data), achieving F1 ≈ 0.22.
- XGBoost achieves the highest AUC (0.659); Random Forest leads on Macro F1 (0.446).
- Hyperparameter tuning of LightGBM yielded only marginal improvement, suggesting
  the model had already converged near optimal settings.
