"""Smoke tests — model builds, accepts data, and one mini-epoch trains.

These tests deliberately do NOT download MNIST (CI-friendly): they construct
fake 28x28 input and check the model architecture and a forward+backward pass.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import build_model  # noqa: E402


def test_model_compiles_and_predicts():
    model = build_model((28, 28, 1), n_classes=10)
    x = np.random.rand(4, 28, 28, 1).astype("float32")
    y = np.array([0, 1, 2, 3])
    out = model.predict(x, verbose=0)
    assert out.shape == (4, 10)
    # A single training step must succeed
    history = model.fit(x, y, epochs=1, verbose=0)
    assert "loss" in history.history


def test_model_handles_letters_classcount():
    model = build_model((28, 28, 1), n_classes=26)
    out = model.predict(np.random.rand(2, 28, 28, 1).astype("float32"), verbose=0)
    assert out.shape == (2, 26)
    # softmax rows should sum to ~1
    np.testing.assert_allclose(out.sum(1), np.ones(2), atol=1e-4)
