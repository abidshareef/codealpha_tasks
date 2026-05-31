# CodeAlpha — Task 3: Handwritten Character Recognition

Identify handwritten digits or alphabets using a **Convolutional Neural
Network**. Supports two datasets out of the box:

- `mnist` — 10 digit classes (0–9), 60k/10k train/test
- `emnist_letters` — 26 letter classes (a–z), via `tensorflow-datasets`

## Pipeline

1. **Loading** — Keras for MNIST, TFDS for EMNIST. EMNIST images are
   stored transposed in the original release; we transpose them back so the
   characters are upright.
2. **Augmentation** — small random rotation/zoom/translation applied online
   inside a `tf.data` pipeline.
3. **Model** — three convolutional blocks (Conv→BN→Conv→Pool→Dropout) →
   global average pooling → 256-unit dense head → softmax.
4. **Training** — Adam, sparse categorical cross-entropy, EarlyStopping,
   ReduceLROnPlateau.
5. **Evaluation** — classification report, confusion matrix, and a 4×4 grid
   of qualitative predictions (green = correct, red = wrong).

## Quickstart

```bash
pip install -r requirements.txt
python main.py --dataset mnist --epochs 15
python main.py --dataset emnist_letters --epochs 20
python predict.py my_digit.png --dataset mnist
```

Expected accuracy:

| Dataset           | Test accuracy |
| ----------------- | ------------- |
| MNIST             | ~99.4%        |
| EMNIST (letters)  | ~94%          |

## Outputs (`artifacts/`)

- `<dataset>_model.keras` — trained model
- `<dataset>_labels.npy` — class label mapping
- `<dataset>_history.png` — training curves
- `<dataset>_confusion.png` — confusion matrix
- `<dataset>_samples.png` — sample predictions

## Extending to words / sentences

The CNN encoder here is the standard backbone for **CRNN** (CNN +
bidirectional LSTM + CTC loss). To extend, slide the conv encoder over a
line image, project each column to a feature vector, feed through a BiLSTM
stack, and decode with CTC. Worth doing as a follow-up project on the IAM
Handwriting database.
