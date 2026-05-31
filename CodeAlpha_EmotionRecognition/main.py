"""Speech Emotion Recognition — CodeAlpha Task 2.

Trains a 2D-CNN on MFCC spectrograms extracted from speech audio.
Supports RAVDESS (filename-encoded labels) and TESS (label in filename).

Run:
    python main.py --epochs 50

Place .wav files inside ./data/ (any sub-folder structure is fine).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import callbacks, layers, models

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
RANDOM_STATE = 42

RAVDESS_EMOTION = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

TESS_KEYWORDS = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "ps",                # pleasant_surprise in TESS
    "pleasant_surprise",
)


def label_from_path(path: Path) -> str | None:
    """Map an audio file to an emotion label (RAVDESS or TESS)."""
    name = path.stem
    parts = name.split("-")
    if len(parts) >= 3 and parts[2] in RAVDESS_EMOTION:
        return RAVDESS_EMOTION[parts[2]]
    low = name.lower()
    for kw in TESS_KEYWORDS:
        if kw in low:
            if kw == "fear":
                return "fearful"
            if kw in ("ps", "pleasant_surprise"):
                return "surprised"
            return kw
    return None


def extract_mfcc(file: Path, n_mfcc: int = 40, max_len: int = 174) -> np.ndarray:
    """Extract a fixed-shape MFCC matrix from an audio file."""
    y, sr = librosa.load(str(file), sr=22_050, duration=3.0, offset=0.5)
    if len(y) == 0:
        raise ValueError("empty audio")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_len:
        pad = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad)))
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc.astype("float32")


def build_dataset() -> tuple[np.ndarray, np.ndarray]:
    if not DATA_DIR.exists():
        raise SystemExit(f"Missing {DATA_DIR}. See README for download instructions.")
    files = list(DATA_DIR.rglob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files in {DATA_DIR}. See README.")
    X, y = [], []
    skipped = 0
    for f in files:
        lab = label_from_path(f)
        if lab is None:
            skipped += 1
            continue
        try:
            X.append(extract_mfcc(f))
            y.append(lab)
        except Exception as exc:
            skipped += 1
            print(f"skip {f.name}: {exc}")
    print(f"Loaded {len(X)} files | skipped {skipped}")
    return np.asarray(X), np.asarray(y)


def build_model(input_shape: tuple[int, ...], n_classes: int) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPool2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPool2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(n_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(hist, out: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(hist.history["accuracy"], label="train")
    plt.plot(hist.history["val_accuracy"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title("Training history")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def plot_confusion(y_true, y_pred, classes, out: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix — Speech Emotion")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def main(epochs: int = 50, batch: int = 32) -> None:
    X, y = build_dataset()
    classes_present = sorted(set(y))
    print(f"Classes: {classes_present}")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X = X[..., np.newaxis]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=RANDOM_STATE
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.1, stratify=y_tr, random_state=RANDOM_STATE
    )
    print(f"train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}")

    model = build_model(X_tr.shape[1:], len(le.classes_))
    model.summary()

    cbs = [
        callbacks.EarlyStopping(patience=10, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(patience=4, factor=0.5, monitor="val_loss"),
        callbacks.ModelCheckpoint(
            ARTIFACTS / "emotion_model.keras",
            save_best_only=True,
            monitor="val_accuracy",
        ),
    ]
    hist = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch,
        callbacks=cbs,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f} | loss: {test_loss:.4f}")

    pred = model.predict(X_te, verbose=0).argmax(1)
    print("\n=== Classification report ===")
    print(classification_report(y_te, pred, target_names=le.classes_))

    plot_history(hist, ARTIFACTS / "history.png")
    plot_confusion(y_te, pred, le.classes_, ARTIFACTS / "confusion.png")
    np.save(ARTIFACTS / "classes.npy", le.classes_)
    print(f"\nArtifacts saved to: {ARTIFACTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    main(args.epochs, args.batch)
