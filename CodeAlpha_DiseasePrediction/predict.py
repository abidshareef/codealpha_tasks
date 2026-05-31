"""Predict disease probability for new patient records."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default="breast_cancer",
        choices=["breast_cancer", "diabetes", "heart"],
    )
    ap.add_argument("--csv", type=Path, required=True, help="patient feature CSV")
    args = ap.parse_args()

    model_path = ARTIFACTS / f"{args.dataset}_best.joblib"
    if not model_path.exists():
        raise SystemExit(f"Train first: python main.py --dataset {args.dataset}")

    model = joblib.load(model_path)
    X = pd.read_csv(args.csv)
    proba = model.predict_proba(X)[:, 1]
    out = X.copy()
    out["probability_positive"] = proba.round(4)
    out["prediction"] = (proba >= 0.5).astype(int)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
