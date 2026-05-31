"""Handwritten Character Recognition — CodeAlpha Task 3.

Trains a CNN on MNIST (digits) or EMNIST-letters (a-z). EMNIST is loaded via
TensorFlow Datasets if available; MNIST ships with Keras.

Run:
    python main.py --dataset mnist --epochs 15
    python main.py --dataset emnist_letters --epochs 20
"""

from __future__ import annotations

import argparse
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import callbacks, layers, models

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
RANDOM_STATE = 42


def load_mnist() -> tuple:
    (xtr, ytr), (xte, yte) = tf.keras.datasets.mnist.load_data()
    xtr = (xtr[..., None] / 255.0).astype("float32")
    xte = (xte[..., None] / 255.0).astype("float32")
    labels = [str(i) for i in range(10)]
    return (xtr, ytr), (xte, yte), labels


def load_emnist_letters() -> tuple:
    """EMNIST letters via tensorflow_datasets (a-z, 26 classes)."""
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise SystemExit(
            "tensorflow_datasets is required for EMNIST. Run "
            "`pip install tensorflow-datasets`."
        ) from exc

    ds_tr, ds_te = tfds.load(
        "emnist/letters", split=["train", "test"], as_supervised=True, batch_size=-1
    )
    xtr, ytr = tfds.as_numpy(ds_tr)
    xte, yte = tfds.as_numpy(ds_te)
    # EMNIST images are stored transposed; flip+rotate to look upright.
    xtr = np.transpose(xtr, (0, 2, 1, 3))
    xte = np.transpose(xte, (0, 2, 1, 3))
    xtr = (xtr / 255.0).astype("float32")
    xte = (xte / 255.0).astype("float32")
    # Labels are 1..26; shift to 0..25.
    ytr = ytr - 1
    yte = yte - 1
    labels = list(string.ascii_lowercase)
    return (xtr, ytr), (xte, yte), labels


def load(dataset: str):
    if dataset == "mnist":
        return load_mnist()
    if dataset == "emnist_letters":
        return load_emnist_letters()
    raise ValueError(dataset)


def build_model(input_shape: tuple[int, ...], n_classes: int) -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D(),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D(),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.4),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(n_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_pipelines(xtr, ytr, xte, yte, batch: int):
    augment = tf.keras.Sequential(
        [
            layers.RandomRotation(0.06),
            layers.RandomZoom(0.06),
            layers.RandomTranslation(0.06, 0.06),
        ]
    )
    train_ds = (
        tf.data.Dataset.from_tensor_slices((xtr, ytr))
        .shuffle(10_000, seed=RANDOM_STATE)
        .batch(batch)
        .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = tf.data.Dataset.from_tensor_slices((xte, yte)).batch(batch).prefetch(
        tf.data.AUTOTUNE
    )
    return train_ds, test_ds


def plot_history(hist, out: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(hist.history["accuracy"], label="train")
    plt.plot(hist.history["val_accuracy"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def plot_confusion(y_true, y_pred, labels, out: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=len(labels) <= 10,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def plot_samples(x, y_true, y_pred, labels, out: Path) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(x), 16, replace=False)
    fig, axs = plt.subplots(4, 4, figsize=(8, 8))
    for ax, i in zip(axs.ravel(), idx):
        ax.imshow(x[i].squeeze(), cmap="gray")
        ok = y_true[i] == y_pred[i]
        ax.set_title(
            f"P:{labels[y_pred[i]]} | T:{labels[y_true[i]]}",
            fontsize=8,
            color="green" if ok else "red",
        )
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def main(dataset: str, epochs: int, batch: int) -> None:
    (xtr, ytr), (xte, yte), labels = load(dataset)
    print(f"Dataset={dataset}  train={xtr.shape}  test={xte.shape}  classes={len(labels)}")

    train_ds, test_ds = make_pipelines(xtr, ytr, xte, yte, batch)
    model = build_model(xtr.shape[1:], len(labels))
    model.summary()

    cbs = [
        callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(patience=2, factor=0.5, monitor="val_loss"),
    ]
    hist = model.fit(train_ds, validation_data=test_ds, epochs=epochs, callbacks=cbs, verbose=2)

    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"\nTest accuracy: {acc:.4f}  loss: {loss:.4f}")

    pred = model.predict(xte, verbose=0).argmax(1)
    print("\n=== Classification report ===")
    print(classification_report(yte, pred, target_names=labels, digits=3))

    plot_history(hist, ARTIFACTS / f"{dataset}_history.png")
    plot_confusion(yte, pred, labels, ARTIFACTS / f"{dataset}_confusion.png")
    plot_samples(xte, yte, pred, labels, ARTIFACTS / f"{dataset}_samples.png")
    model.save(ARTIFACTS / f"{dataset}_model.keras")
    np.save(ARTIFACTS / f"{dataset}_labels.npy", np.array(labels))
    print(f"\nArtifacts saved to: {ARTIFACTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "emnist_letters"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    main(args.dataset, args.epochs, args.batch)
