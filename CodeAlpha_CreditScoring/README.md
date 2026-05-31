# CodeAlpha — Task 1: Credit Scoring Model

Predict an individual's **creditworthiness** from past financial data using
classical classification algorithms, with rigorous evaluation via Precision,
Recall, F1, and ROC-AUC.

## Pipeline

1. **Data loading** — German Credit dataset (`credit-g`) from OpenML, with an
   automatic fallback to a realistic synthetic dataset if offline.
2. **Preprocessing** — `StandardScaler` for numeric features, `OneHotEncoder`
   for categorical features, wired through a single `ColumnTransformer`.
3. **Models compared**
   - Logistic Regression (class-balanced)
   - Decision Tree (max depth 8)
   - Random Forest (400 trees)
   - Gradient Boosting
4. **Evaluation** — 5-fold stratified CV ROC-AUC during model selection, then
   held-out test set: precision, recall, F1, ROC-AUC, confusion matrix, ROC
   curves.
5. **Persistence** — best model saved to `artifacts/best_model.joblib`.

## Quickstart

```bash
pip install -r requirements.txt
python main.py            # train + evaluate + save artifacts
python predict.py         # score a built-in example
python predict.py --csv my_applicants.csv
```

## Outputs (`artifacts/`)

- `metrics.csv` — comparison table across all models
- `roc_curves.png` — ROC of every model overlaid
- `confusion_best.png` — confusion matrix for the best model
- `best_model.joblib` — serialized scikit-learn pipeline (preprocess + model)

## Why these choices

- **Stratified split + stratified CV** keep the class ratio intact — important
  for credit data where the "bad" class is the minority.
- **Class-weight balancing** counteracts class imbalance without resampling
  artifacts.
- **ROC-AUC as primary metric** is threshold-independent and aligned with how
  credit cutoffs are tuned in production.
- **Pipelines, not loose preprocessing**, prevent target leakage into scaling.
