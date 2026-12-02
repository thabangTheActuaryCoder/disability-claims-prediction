# Disability Claims Prediction

Predictive modelling for disability claim incidence within group risk schemes. Built for a Momentum Corporate ML Engineer case study (Round 2).

## Overview

The project tackles two exercises:

1. **Exercise 1** — Productionising a disability claims model: AWS architecture, CI/CD and governance, production incident response. See [`docs/`](docs/).
2. **Exercise 2** — Build a predictive model on a 100 000-row synthetic dataset. Target variable `Claim_12M` (binary, ~3% positive rate). See [`notebooks/modelling.ipynb`](notebooks/modelling.ipynb).

## Dataset

- 100 000 rows, 19 columns
- Severe class imbalance: 97% negative / 3% positive
- Notable data-quality issues handled in the pipeline: space-formatted Salary strings, Age outliers (999), missing values in Service_Years (10k), Salary (5k), Hospital_Admissions (3k), high-cardinality Scheme_Code (200 levels), constant Feature_Run_Date column

Place the CSV at `data/disability_claims.csv` (not committed to git due to size).

## Models

| Model | Approach |
|---|---|
| Logistic Regression | Baseline. StandardScaler + balanced class weights. |
| XGBoost | Depth-1 stumps (1 000 rounds, lr 0.02) — heavy regularisation to prevent overfitting on 3% positives. |
| DNN (MLPClassifier) | Ensemble of 10 networks (256 → 128 → 64), RandomOverSampler on training fold, single-epoch training. |

## Project Structure

```
disability-claims-prediction/
├── README.md
├── requirements.txt
├── data/
│   └── disability_claims.csv        # Place dataset here (not in git)
├── notebooks/
│   └── modelling.ipynb              # Exercise 2: EDA, training, evaluation
├── docs/
│   ├── exercise1_architecture.md    # Exercise 1A: AWS architecture
│   ├── exercise1_deployment.md      # Exercise 1B: Deployment & governance
│   └── exercise1_incident.md        # Exercise 1C: Incident response
└── src/
    ├── __init__.py
    ├── config.py                    # Paths, constants, column definitions
    ├── data_processing.py           # Cleaning, imputation, encoding
    ├── train.py                     # Model training pipeline
    └── evaluate.py                  # Metrics, plots, SHAP
```

## Setup

```bash
git clone https://github.com/thabangTheActuaryCoder/disability-claims-prediction.git
cd disability-claims-prediction
pip install -r requirements.txt
```

Place the CSV dataset at `data/disability_claims.csv`.

## Usage

Run the full training pipeline from the command line:

```bash
python -m src.train
```

Or open the notebook for the full walkthrough:

```bash
jupyter notebook notebooks/modelling.ipynb
```

## Evaluation

Metrics reported for each model:

- Classification report (precision, recall, F1)
- ROC-AUC and PR-AUC (PR-AUC is more informative for imbalanced data)
- Confusion matrix
- Calibration curve
- Cumulative gains / lift chart
- SHAP feature importance (XGBoost)
