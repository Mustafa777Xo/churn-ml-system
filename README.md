# Customer Churn Prediction System

Production-oriented churn prediction system with reproducible training, versioned artifacts, batch scoring, API inference, drift detection, and retraining triggers.

## Results

Measured on the Telco Customer Churn dataset (7,043 customers) with a stratified 80/20 split, so 1,409 customers are held out for validation.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic regression (baseline) | 0.634 | 0.842 | 0.657 | 0.559 | 0.604 |
| XGBoost | 0.658 | 0.842 | 0.650 | 0.527 | 0.582 |

Precision, recall and F1 are at a 0.5 threshold. Three-fold cross-validation of XGBoost on the training split gives PR-AUC 0.655 ± 0.009 and ROC-AUC 0.843 ± 0.009.

XGBoost is ahead only on PR-AUC, the primary metric, and by a small margin. ROC-AUC is the same, and the baseline has the higher F1 at 0.5.

### Cost-based threshold

A missed churner is assumed to cost five times a false alarm. Both models then choose a threshold of 0.14 instead of 0.5:

| Model | Threshold | Precision | Recall | Missed churners | False alarms | Cost | Cost at 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.14 | 0.437 | 0.922 | 29 | 444 | 589 | 934 |
| XGBoost | 0.14 | 0.447 | 0.904 | 36 | 418 | 598 | 991 |

The threshold is chosen on the same validation split these figures are reported on, and there is no separate test set, so the threshold figures are optimistic.

Reproduced at commit `361fa42` with scikit-learn 1.10.0 and xgboost 3.5.0. `requirements.txt` does not pin versions, so other versions may give slightly different numbers.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## Data

Place the raw dataset at:

```
data/raw/Telco-Customer-Churn.csv
```

## Train models

Baseline (logistic regression):

```bash
python -m src.models.train --model logistic
```

Improved (XGBoost):

```bash
python -m src.models.train --model xgboost
```

Training also writes the drift reference file to `data/processed/reference.csv`.

## Start API

```bash
uvicorn src.api.main:app --port 8000
```

POST `/predict` accepts either a single `record` or a list of `records`.

## Batch scoring

```bash
python -m src.batch.score --input data/raw/Telco-Customer-Churn.csv --output reports/preds.csv --model-version latest
```

## Drift report

```bash
python -m src.monitoring.drift --reference data/processed/reference.csv --current data/raw/Telco-Customer-Churn.csv --out reports/drift_report.html --out-json reports/drift_report.json
```

## Retraining triggers

```bash
python -m src.monitoring.triggers --drift reports/drift_report.json --metadata models/<version>/metadata.json
```

## Risk analysis

- Class imbalance: Churn is a minority class, so PR-AUC is the primary metric to reflect minority performance.
- Data drift: Behavior and product mix can shift; a drift report is generated and used as a retraining trigger.
- Training-serving skew: The same clean_data() and preprocessing pipeline are used in training and inference.
- Feature availability: Inference requires the same raw features; schema validation rejects missing or invalid fields.
- Overfitting: Baseline vs XGBoost comparison, CV metrics, and mild tuning reduce overfit risk.

## Tests

```bash
PYTHONPATH=. pytest -q
```
