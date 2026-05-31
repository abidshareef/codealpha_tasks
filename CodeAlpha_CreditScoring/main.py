"""Credit Scoring Model — CodeAlpha Task 1.

Predicts an individual's creditworthiness from past financial data using
Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting.

Run:
    python main.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
RANDOM_STATE = 42


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the German Credit dataset; fall back to a realistic synthetic one."""
    try:
        ds = fetch_openml(name="credit-g", version=1, as_frame=True)
        X = ds.data
        y = (ds.target == "good").astype(int)
        print(f"Loaded German Credit (OpenML): {X.shape}")
        return X, y
    except Exception as exc:  # offline / openml down
        print(f"OpenML unavailable ({exc}); generating synthetic credit data.")
        return _synthetic()


def _synthetic(n: int = 3000, seed: int = RANDOM_STATE) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 75, n)
    income = rng.normal(55_000, 22_000, n).clip(8_000, None)
    debt = rng.normal(18_000, 12_000, n).clip(0, None)
    payment_history = rng.integers(0, 10, n)        # 0 perfect, 9 worst
    credit_lines = rng.integers(0, 12, n)
    employment_yrs = rng.integers(0, 40, n)
    dti = debt / income
    score = (
        -2.0 * dti
        + 0.025 * (income / 10_000)
        - 0.45 * payment_history
        + 0.05 * employment_yrs
        + 0.012 * age
        + rng.normal(0, 0.5, n)
    )
    prob_good = 1.0 / (1.0 + np.exp(-score))
    y = (rng.random(n) < prob_good).astype(int)
    X = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "debt": debt,
            "dti": dti,
            "payment_history": payment_history,
            "credit_lines": credit_lines,
            "employment_yrs": employment_yrs,
        }
    )
    return X, pd.Series(y, name="creditworthy")


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ]
    )


def get_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "decision_tree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def evaluate(pipe: Pipeline, X_te: pd.DataFrame, y_te: pd.Series) -> tuple[dict, np.ndarray]:
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return (
        {
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
        },
        proba,
    )


def plot_roc(curves: dict, out: Path) -> None:
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, auc) in curves.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Credit Scoring")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def plot_confusion(y_true, y_pred, name: str, out: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["bad", "good"],
        yticklabels=["bad", "good"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def main() -> None:
    X, y = load_data()
    print(f"Class balance: {y.value_counts(normalize=True).round(3).to_dict()}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    pre = build_preprocessor(X_tr)

    rows, curves = [], {}
    best = None  # (name, auc, pipe, pred)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    for name, est in get_models().items():
        pipe = Pipeline([("pre", pre), ("clf", est)])
        cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        pipe.fit(X_tr, y_tr)
        metrics, proba = evaluate(pipe, X_te, y_te)
        metrics.update({"model": name, "cv_roc_auc": cv_auc})
        rows.append(metrics)

        fpr, tpr, _ = roc_curve(y_te, proba)
        curves[name] = (fpr, tpr, metrics["roc_auc"])
        if best is None or metrics["roc_auc"] > best[1]:
            best = (name, metrics["roc_auc"], pipe, (proba >= 0.5).astype(int))

    df = pd.DataFrame(rows)[
        ["model", "cv_roc_auc", "roc_auc", "precision", "recall", "f1"]
    ].sort_values("roc_auc", ascending=False)
    df.to_csv(ARTIFACTS / "metrics.csv", index=False)
    print("\n=== Test-set performance ===")
    print(df.to_string(index=False))

    plot_roc(curves, ARTIFACTS / "roc_curves.png")
    plot_confusion(y_te, best[3], best[0], ARTIFACTS / "confusion_best.png")

    print(f"\n=== Detailed report — {best[0]} ===")
    print(classification_report(y_te, best[3], target_names=["bad", "good"]))

    joblib.dump(best[2], ARTIFACTS / "best_model.joblib")
    # Persist a one-row template so predict.py can build a valid example
    # regardless of which dataset (OpenML or synthetic) was used at train time.
    X_tr.head(1).to_csv(ARTIFACTS / "feature_template.csv", index=False)
    print(f"\nBest model: {best[0]}  AUC={best[1]:.3f}")
    print(f"Artifacts saved to: {ARTIFACTS}")


if __name__ == "__main__":
    main()
