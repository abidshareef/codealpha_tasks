"""Predict the character/digit in a single image file.

Run:
    python predict.py path\\to\\image.png --dataset mnist
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"


def preprocess(img_path: Path) -> np.ndarray:
    img = Image.open(img_path).convert("L")
    img = ImageOps.invert(img) if np.mean(img) > 127 else img  # white digit on black
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.asarray(img, dtype="float32") / 255.0
    return arr[np.newaxis, ..., np.newaxis]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "emnist_letters"])
    args = ap.parse_args()

    model_path = ARTIFACTS / f"{args.dataset}_model.keras"
    labels_path = ARTIFACTS / f"{args.dataset}_labels.npy"
    if not (model_path.exists() and labels_path.exists()):
        raise SystemExit(f"Train first: python main.py --dataset {args.dataset}")

    model = tf.keras.models.load_model(model_path)
    labels = np.load(labels_path)
    x = preprocess(args.image)
    proba = model.predict(x, verbose=0)[0]
    order = np.argsort(proba)[::-1]
    print(f"\nFile: {args.image.name}")
    for i in order[:3]:
        print(f"  {labels[i]:<3s} {proba[i]:.3f}")


if __name__ == "__main__":
    main()
