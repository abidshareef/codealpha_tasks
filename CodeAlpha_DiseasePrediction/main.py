"""Disease Prediction from Medical Data — CodeAlpha Task 4.

Trains and compares Logistic Regression, SVM, Random Forest, and XGBoost on
classic UCI medical datasets:

    * breast_cancer — sklearn built-in (Wisconsin diagnostic, 569 rows)
    * diabetes     — Pima Indians via OpenML (768 rows)
    * heart        — Statlog Heart via OpenML (270 rows)

Run:
    python main.py --dataset breast_cancer
    python main.py --dataset diabetes
    python main.py --dataset heart
    python main.py --dataset all
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
RANDOM_STATE = 42


def load_dataset(name: str) -> tuple[pd.DataFrame, pd.Series]:
    if name == "breast_cancer":
        ds = load_breast_cancer()
        X = pd.DataFrame(ds.data, columns=ds.feature_names)
        # In sklearn, target=0 is malignant (the positive class clinically).
        # Flip so 1 = malignant for clarity in metrics like recall.
        y = pd.Series((ds.target == 0).astype(int), name="malignant")
        return X, y

    if name == "diabetes":
        ds = fetch_openml("diabetes", version=1, as_frame=True)
        X = ds.data.astype(float)
        y = (ds.target == "tested_positive").astype(int)
        y.name = "diabetic"
        return X, y

    if name == "heart":
        ds = fetch_openml("heart-statlog", version=1, as_frame=True)
        X = ds.data.astype(float)
        y = (ds.target == "present").astype(int)
        y.name = "heart_disease"
        return X, y

    raise ValueError(f"unknown dataset: {name}")


def get_models() -> dict[str, object]:
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "svm_rbf": SVC(
            probability=True, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return models


def evaluate_dataset(name: str) -> tuple[pd.DataFrame, str, float]:
    X, y = load_dataset(name)
    print(f"\n=== {name} ===")
    print(f"shape={X.shape}  positives={y.mean():.3f}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    rows, curves = [], {}
    best: tuple[str, float, Pipeline, np.ndarray] | None = None
    for mname, est in get_models().items():
        pipe = Pipeline([("scale", StandardScaler()), ("clf", est)])
        cv_auc = cross_val_score(
            pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1
        ).mean()
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        m = {
            "model": mname,
            "cv_roc_auc": cv_auc,
            "test_roc_auc": roc_auc_score(y_te, proba),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
        }
        rows.append(m)
        fpr, tpr, _ = roc_curve(y_te, proba)
        curves[mname] = (fpr, tpr, m["test_roc_auc"])
        if best is None or m["test_roc_auc"] > best[1]:
            best = (mname, m["test_roc_auc"], pipe, pred)

    df = pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False)
    df.to_csv(ARTIFACTS / f"{name}_metrics.csv", index=False)
    print(df.to_string(index=False))

    # ROC curves
    plt.figure(figsize=(7, 6))
    for mname, (fpr, tpr, auc) in curves.items():
        plt.plot(fpr, tpr, label=f"{mname} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} — ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / f"{name}_roc.png", dpi=120)
    plt.close()

    # Confusion matrix for best model
    cm = confusion_matrix(y_te, best[3])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{name} — Confusion ({best[0]})")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / f"{name}_confusion.png", dpi=120)
    plt.close()

    print(f"\n=== Detailed report — {best[0]} ===")
    print(classification_report(y_te, best[3], digits=3))

    joblib.dump(best[2], ARTIFACTS / f"{name}_best.joblib")
    print(f"Best model: {best[0]}  AUC={best[1]:.3f} -> artifacts/{name}_best.joblib")
    return df, best[0], best[1]


def main(dataset: str) -> None:
    targets = (
        ["breast_cancer", "diabetes", "heart"] if dataset == "all" else [dataset]
    )
    summary = []
    for name in targets:
        try:
            _, best_name, best_auc = evaluate_dataset(name)
            summary.append({"dataset": name, "best_model": best_name, "test_roc_auc": best_auc})
        except Exception as exc:
            print(f"[skip {name}] {exc}")
    if len(summary) > 1:
        print("\n=== Cross-dataset summary ===")
        print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="breast_cancer",
        choices=["breast_cancer", "diabetes", "heart", "all"],
    )
    args = ap.parse_args()
    main(args.dataset)
