"""Smoke tests — make sure the pipeline trains and predicts without errors.

Run:
    pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import _synthetic, build_preprocessor, evaluate, get_models  # noqa: E402
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def test_synthetic_shape_and_balance():
    X, y = _synthetic(n=500, seed=0)
    assert X.shape == (500, 7)
    assert set(y.unique()) == {0, 1}
    # roughly mid-range balance — should never collapse to one class
    assert 0.2 < y.mean() < 0.8


def test_full_pipeline_fits_and_scores():
    X, y = _synthetic(n=400, seed=1)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=1
    )
    pre = build_preprocessor(X_tr)
    for name, est in get_models().items():
        pipe = Pipeline([("pre", pre), ("clf", est)])
        pipe.fit(X_tr, y_tr)
        metrics, proba = evaluate(pipe, X_te, y_te)
        assert proba.shape == (len(y_te),)
        assert 0.0 <= metrics["roc_auc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0


def test_models_beat_random():
    """Random Forest on synthetic data should comfortably beat AUC=0.5."""
    X, y = _synthetic(n=1500, seed=2)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=2
    )
    pre = build_preprocessor(X_tr)
    pipe = Pipeline([("pre", pre), ("clf", get_models()["random_forest"])])
    pipe.fit(X_tr, y_tr)
    metrics, _ = evaluate(pipe, X_te, y_te)
    assert metrics["roc_auc"] > 0.7, metrics
