"""Smoke tests for the disease prediction pipeline.

Uses sklearn's bundled breast_cancer dataset so tests are offline-safe.

Run:
    pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import get_models, load_dataset  # noqa: E402
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def test_breast_cancer_loads():
    X, y = load_dataset("breast_cancer")
    assert X.shape[0] == 569
    assert set(y.unique()) == {0, 1}
    # malignant flipped to 1 — should be ~37% prevalence
    assert 0.3 < y.mean() < 0.5


def test_models_train_and_score_well():
    X, y = load_dataset("breast_cancer")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    for name, est in get_models().items():
        pipe = Pipeline([("scale", StandardScaler()), ("clf", est)])
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, proba)
        # breast_cancer is easy — every model should score very high
        assert auc > 0.9, (name, auc)
