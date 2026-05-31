# CodeAlpha — Task 4: Disease Prediction from Medical Data

Predict the probability of disease from structured patient data using
**Logistic Regression**, **SVM (RBF)**, **Random Forest**, and **XGBoost**.

## Datasets

| Key             | Source                        | Target                |
| --------------- | ----------------------------- | --------------------- |
| `breast_cancer` | sklearn (UCI Wisconsin)       | malignant vs benign   |
| `diabetes`      | OpenML — Pima Indians         | diabetic vs non-      |
| `heart`         | OpenML — Heart-Statlog        | heart disease present |

All three load programmatically — no manual download. For breast cancer the
target is flipped so `1 = malignant`, which makes recall the clinically
meaningful "do we catch the malignant cases" metric.

## Pipeline

1. **Loading** with stratified 80/20 train/test split.
2. **Scaling** — `StandardScaler` (matters for SVM and Logistic Regression;
   harmless for trees).
3. **Modeling** — Pipeline(scale → classifier) for every algorithm so
   preprocessing never leaks test statistics.
4. **Selection** — 5-fold stratified CV ROC-AUC on the training split.
5. **Held-out evaluation** — precision, recall, F1, ROC-AUC, confusion
   matrix, ROC curves overlaid for all models.
6. **Persistence** — best model serialized with `joblib`.

## Quickstart

```bash
pip install -r requirements.txt
python main.py --dataset breast_cancer
python main.py --dataset diabetes
python main.py --dataset heart
python main.py --dataset all
python predict.py --dataset breast_cancer --csv my_patients.csv
```

## Outputs (`artifacts/`)

For each dataset:

- `<dataset>_metrics.csv` — per-model comparison table
- `<dataset>_roc.png` — ROC curves for all models
- `<dataset>_confusion.png` — confusion matrix of the best model
- `<dataset>_best.joblib` — saved best pipeline

## Why these choices

- **Class-weight balancing** for the imbalanced datasets (heart, diabetes).
- **CV on the train fold only** keeps the test fold genuinely held-out.
- **Multiple algorithms compared on the same split** so the winning model
  isn't an artefact of split variance — the metrics file makes the
  comparison explicit.
- **XGBoost is optional** — code degrades gracefully if it's not installed.
