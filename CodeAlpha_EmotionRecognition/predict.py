"""Predict emotion for a single .wav file using the trained model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from main import extract_mfcc

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path, help="path to a .wav file")
    args = ap.parse_args()

    model_path = ARTIFACTS / "emotion_model.keras"
    classes_path = ARTIFACTS / "classes.npy"
    if not (model_path.exists() and classes_path.exists()):
        raise SystemExit("Train first with `python main.py`.")

    model = tf.keras.models.load_model(model_path)
    classes = np.load(classes_path, allow_pickle=True)
    feat = extract_mfcc(args.audio)[np.newaxis, ..., np.newaxis]
    proba = model.predict(feat, verbose=0)[0]
    order = np.argsort(proba)[::-1]
    print(f"\nFile: {args.audio.name}")
    for i in order[:3]:
        print(f"  {classes[i]:<10s} {proba[i]:.3f}")


if __name__ == "__main__":
    main()
