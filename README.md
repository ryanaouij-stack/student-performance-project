# Student Performance Project

This project builds a small, reproducible and interpretable machine-learning pipeline on the **Students Performance in Exams** dataset (Kaggle; N=1,000).

It focuses on **predicting exam success (pass/fail)** under two realistic settings to address **data leakage** concerns:
- **Task A (Pre-exam / Early warning)**: predict pass/fail using **demographic & background variables only** (no exam scores).
- **Task B (Post-exam / Upper bound sanity check)**: predict pass/fail using **demographics + exam scores** (expected near-perfect performance because the target is derived from scores).

Additionally, the project includes an optional **regression** task:
- Predict `final_grade` using **categorical variables only** (scores excluded) as a leakage-free diagnostic.

---

## Project Overview

- **Dataset**: cleaned Student Performance dataset (CSV included in `data/`)
- **Targets**
  - `final_grade` = average(math, reading, writing)
  - `pass_fail` = 1 if `final_grade >= 60`, else 0
- **Models compared (classification)**
  - Logistic Regression
  - Decision Tree (shallow, depth=3)
  - Random Forest
- **Evaluation**
  - Accuracy, Precision, Recall, F1-score, ROC-AUC
  - Confusion matrices
  - ROC curve comparison
- **Reproducibility**
  - Fixed `random_state` for split and stochastic models
  - Preprocessing fitted on training data only (Pipeline / ColumnTransformer)

All results are generated automatically by running the main script.

---

## Setup

This project uses **Python 3.10+**.

Install the required dependencies with:
```bash
pip install -r requirements.txt
```

(Alternatively, if you use conda)
```bash
conda env create -f environment.yml
conda activate student-performance-project
```

---

## Usage

From the project root:
```bash
python main.py
```

### Expected Output

Running `python main.py` will:
- Generate exploratory data analysis (EDA) figures in `results/figures/`
- Train and evaluate models for Classification Task A (Pre-exam / no scores)
- Train and evaluate models for Classification Task B (Post-exam / with scores)
- Train and evaluate regression models (categorical variables only)
- Save all metrics to CSV files in `results/metrics/`
- Save all visualizations to PNG files in `results/figures/`

**Execution time:** Approximately 30-60 seconds on typical hardware.

**Example terminal output:**
```
[INFO] Figures saved to: .../results/figures

======================================================================
CLASSIFICATION TASK A: Pre-exam Prediction (Early Warning / NO SCORES)
======================================================================
[INFO] Prepared data (Pre-exam)
Train shape: (800, 17)  Test shape: (200, 17)
Categorical cols: ['gender', 'race/ethnicity', ...]
Numeric cols: []

=== Metrics (Pre-exam / test set) ===
[Table displayed with accuracy, precision, recall, F1, ROC-AUC]

[SAVED] .../metrics_classification_pre_exam.csv
[DONE] Classification (Pre-exam). Metrics: ... | Figures: ...
...
```

---

## Output

Running `python main.py` generates:

**Metrics** (`results/metrics/`)
- `metrics_classification_pre_exam.csv` — Task A (Pre-exam / no scores)
- `metrics_classification_post_exam.csv` — Task B (Post-exam / with scores)
- `metrics_regression.csv` — Regression (CAT-only)

**Interpretability tables:**
- `logreg_coefficients_pre_exam.csv`, `tree_importances_pre_exam.csv`
- `logreg_coefficients_post_exam.csv`, `tree_importances_post_exam.csv`

**Figures** (`results/figures/`)

*EDA:*
- `scores_hist.png`
- `correlation_heatmap.png`
- `pass_rate_by_lunch.png`
- `pass_rate_by_test_preparation_course.png`
- `pass_rate_by_parental_level_of_education.png`

*Classification:*
- `roc_curve_pre_exam.png`, `confusion_matrix_pre_exam_random_forest.png`
- `roc_curve_post_exam.png`, `confusion_matrix_post_exam_random_forest.png`

*Regression diagnostics:*
- `reg_pred_vs_actual_linear.png`
- `reg_residuals_linear.png`

---

## Testing

Unit tests are provided in `tests/`

Run:
```bash
pytest -q
```

**Expected:** All tests pass (4 tests including anti-leakage checks).

---

## Project Structure
```
student-performance-project/
├── data/
│   └── StudentsPerformance_clean.csv
├── src/
│   └── student_performance/
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── models.py
│       └── viz.py
├── tests/
│   ├── test_data.py
│   ├── test_pipeline.py
│   └── test_leakage.py
├── results/
│   ├── figures/
│   └── metrics/
├── main.py
├── requirements.txt
├── environment.yml
└── README.md
```

---

## Reproducibility

- Deterministic train/test split and model training using a fixed `random_state=42` where applicable.
- No hardcoded paths: data is loaded via relative paths (`pathlib`).
- All preprocessing fitted on training data only to prevent data leakage.

---

## Data Source

**Original dataset:** Student Performance in Exams (Kaggle), by Jakki Seshapanpu (spscientist).
https://www.kaggle.com/datasets/spscientist/students-performance-in-exams
 
The repository includes a cleaned CSV version used in this project:  
`data/StudentsPerformance_clean.csv`