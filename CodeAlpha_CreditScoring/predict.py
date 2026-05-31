"""Score new applicants using the saved best model.

Run:
    python predict.py --csv new_applicants.csv
or with no args to score the saved feature template.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "best_model.joblib"
TEMPLATE_PATH = ARTIFACTS / "feature_template.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, help="CSV of applicants matching training schema")
    args = ap.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"Model not found: {MODEL_PATH}. Run `python main.py` first.")

    model = joblib.load(MODEL_PATH)
    if args.csv:
        X = pd.read_csv(args.csv)
    else:
        if not TEMPLATE_PATH.exists():
            raise SystemExit(
                "No feature template found. Re-train (`python main.py`) or pass --csv."
            )
        X = pd.read_csv(TEMPLATE_PATH)
        print(f"(scoring saved feature template from {TEMPLATE_PATH.name})\n")

    proba = model.predict_proba(X)[:, 1]
    out = X.copy()
    out["probability_good"] = proba.round(4)
    out["decision"] = ["APPROVE" if p >= 0.5 else "DECLINE" for p in proba]
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
