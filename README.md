# Diabetes Classification — Leakage-Aware ML Benchmark

[![Unit tests](https://github.com/fedia-ahmad/diabetes-classification-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/fedia-ahmad/diabetes-classification-ml/actions/workflows/tests.yml)

A reproducible educational machine learning project based on my earlier university ML coursework. It compares seven supervised algorithms on structured data to predict a binary dataset outcome, with a dummy baseline, stratified cross-validation, fit-safe preprocessing, held-out evaluation, and model inspection.

> **Research and education only.** This project is not clinically validated and must not be used for diagnosis, screening, treatment, or individual health decisions.

## Interactive Dashboard

Built with Streamlit to explore model comparisons,
evaluation metrics, and feature importance.

![Streamlit Dashboard](results/dashboard.png)

![Cross-validation model comparison](results/cv_comparison.png)

## Objective

Build and evaluate a complete classification workflow, prioritizing valid evaluation over inflated accuracy. Model selection is based on mean cross-validation ROC-AUC, not held-out test performance.

## Dataset

The provided academic CSV contains 768 rows, eight input features, and a binary `Outcome` label (500 negatives, 268 positives). The exact original distribution source and license have not been verified. It resembles the commonly used Pima diabetes dataset; verify provenance and permissions before publicly distributing it. See [data instructions](data/README.md). The data file is intentionally ignored by Git.

- **Inputs:** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age.
- **Missing measurements:** zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as unavailable and median-imputed.
- **Split:** 614 training rows / 154 held-out rows, stratified by outcome (seed 42).
- No exact duplicate feature rows were found in the supplied dataset.

![Training data audit](results/eda_overview.png)

## Method

1. Validate schema, labels, numeric values, and exact duplicate feature rows.
2. Create a stratified 80/20 split before learned preprocessing.
3. Use training-only EDA and a scikit-learn pipeline: zero-to-missing mapping → median imputation → scaling where appropriate → classifier.
4. Compare one dummy baseline and seven classifiers using the same five stratified CV folds and compact hyperparameter grids. Class weighting is evaluated for supported models; no global oversampling is performed.
5. Select the highest mean CV ROC-AUC, refit on all training rows, and evaluate only the selected pipeline on the held-out split using its default classification rule.
6. Record aggregate metrics and confidence interval; inspect descriptive held-out permutation importance without using it to tune the model.

## Cross-validation results

These are the actual training-run results (means across five folds, after tuning each model on those folds). They are model-selection scores, not independent performance estimates.

| Model | CV ROC-AUC | CV accuracy | CV F1 |
|---|---:|---:|---:|
| **SVM (RBF)** | **0.8493 ± 0.0095** | 0.7622 | 0.6775 |
| Logistic Regression | 0.8450 ± 0.0130 | 0.7671 | 0.6823 |
| Random Forest | 0.8400 ± 0.0181 | 0.7785 | 0.7017 |
| Gradient Boosting | 0.8343 ± 0.0192 | 0.7752 | 0.6247 |
| K-Nearest Neighbors | 0.8337 ± 0.0352 | 0.7524 | 0.5940 |
| Gaussian Naive Bayes | 0.8281 ± 0.0096 | 0.7623 | 0.6369 |
| Decision Tree | 0.7927 ± 0.0231 | 0.6888 | 0.6527 |
| Dummy (most frequent) | 0.5000 ± 0.0000 | 0.6515 | 0.0000 |

SVM parameters: `C=1`, `gamma=0.01`, `class_weight="balanced"`. Its CV advantage over Logistic Regression is small; it does not establish statistical superiority.

## Held-out results — selected SVM only

| Metric | Result |
|---|---:|
| ROC-AUC | **0.8096** |
| Approximate 95% bootstrap ROC-AUC interval | 0.7391–0.8720 |
| Average precision | 0.6921 |
| Accuracy | 0.7403 |
| Balanced accuracy | 0.7361 |
| Precision (positive label) | 0.6094 |
| Recall (positive label) | 0.7222 |
| F1 (positive label) | 0.6610 |

Confusion matrix (rows: true labels; columns: predicted labels): TN = 75, FP = 25, FN = 15, TP = 39.

![Held-out confusion matrix, ROC and precision-recall curves](results/test_performance.png)

### Model inspection

Permutation importance measures the average decrease in held-out ROC-AUC when each feature is shuffled. Glucose was the most influential feature in this experiment. This is descriptive, not causal evidence or a clinical conclusion.

![Permutation importance](results/feature_importance.png)

## Project structure

```text
diabetes-classification-ml/
├── app.py                       # Optional Streamlit educational dashboard
├── data/                        # Local dataset (ignored by Git)
├── diabetes_ml/
│   ├── data.py                  # Validation, missing-value conventions, split
│   ├── eda.py                   # Training-only exploratory plots
│   ├── models.py                # Pipelines and model search spaces
│   ├── evaluate.py              # Metrics, curves, permutation importance
│   └── train.py                 # CV selection, held-out evaluation, persistence
├── models/                      # Locally generated model (ignored by Git)
├── results/                     # Aggregate metrics and visualizations
├── tests/                       # Reproducible tests with synthetic fixtures
├── .github/workflows/tests.yml  # CI configuration
├── requirements.txt
├── requirements-demo.txt
└── LEARNING_GUIDE_AR.md
```

## Run locally

Tested core pipeline with Python 3.12.16; use Python 3.12 and the pinned dependencies. From the repository root:

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m diabetes_ml.eda
.\.venv\Scripts\python.exe -m diabetes_ml.train
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Linux/macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m diabetes_ml.eda
.venv/bin/python -m diabetes_ml.train
.venv/bin/python -m unittest discover -s tests -v
```

The data file must be present at `data/diabetes.csv` or use `--data PATH`. Model training produces `models/best_model.joblib` and the files under `results/`. Use `--jobs 2` for two CV worker processes. The CSV with all results and selected parameters is [cv_model_comparison.csv](results/cv_model_comparison.csv); the complete held-out metrics are [test_metrics.json](results/test_metrics.json).

### Optional Streamlit demo

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard displays aggregate metrics, plots and (with the exact local dataset and locally trained artifact) selected held-out examples. It does not accept personal health inputs. The core pipeline and tests were executed; the optional dashboard was syntax-checked but not interactively run in the available environment.

### Tests

Seven unit tests verify schema checking, invalid-label and duplicate-row rejection, missing-value handling, stratified split reproducibility, train-only median fitting, and fitting/scoring all candidate model pipelines. A GitHub Actions workflow is provided to run these tests without the original data; it has not yet been run on GitHub.

## What changed from the original notebook?

- Prevented random oversampling before the train/test split (a source of leakage).
- Moved learned imputation and scaling inside each CV fold.
- Corrected the order of actual and predicted labels in evaluation metrics.
- Retained all eight inputs instead of dropping insulin based on a full-dataset analysis.
- Replaced absolute local paths with portable CLI arguments and paths.
- Separated model selection from final held-out evaluation.

## Limitations and future work

- This is a small, historical educational dataset with unverified provenance and unknown generalizability; zero-as-missing is a dataset-specific convention.
- The original coursework already explored the dataset. The held-out partition is isolated within this revised run, not an independent new cohort or external validation.
- CV scores are selected by hyperparameter tuning; nested CV could provide stronger comparison estimates.
- The default decision rule is not clinically optimized; decision scores are not calibrated individual risk probabilities.
- The bootstrap interval reflects test-row sampling variation, not all data/model uncertainty.
- No subgroup or external validation, calibration study, or clinical usability assessment was performed.
- Future experiments should use new data or nested CV, compare train-fold-only resampling to class weighting, and evaluate the impact of retaining insulin. Do not tune against the reported holdout.
- Model artifacts and raw data are excluded from Git; only publish data and materials you have rights to share. Credit the original coursework collaborators in the public README before publication if applicable. No software license has been assigned on the owner's behalf.

## Technologies

Python · pandas · NumPy · scikit-learn · Matplotlib · joblib · Streamlit (optional) · unittest · GitHub Actions
