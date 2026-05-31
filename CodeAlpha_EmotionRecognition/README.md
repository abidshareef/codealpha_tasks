# CodeAlpha — Task 2: Speech Emotion Recognition

Recognize human emotions (happy, sad, angry, fearful, disgust, surprised,
neutral, calm) from speech audio using **MFCC features** + a **2D
Convolutional Neural Network**.

## Pipeline

1. **Audio loading** — `librosa.load` at 22.05 kHz, fixed 3 s window.
2. **Feature extraction** — 40-band MFCC, padded/truncated to 174 frames →
   `(40, 174)` matrix per clip.
3. **Labeling**
   - **RAVDESS** — emotion is encoded in the third position of the filename
     (e.g. `03-01-05-...` → angry).
   - **TESS** — emotion keyword appears in the filename (`OAF_back_angry.wav`).
4. **Model** — 2D-CNN with three conv blocks (BatchNorm + MaxPool) followed by
   global average pooling and a 128-unit dense head. Softmax over the
   discovered classes.
5. **Training** — Adam, sparse categorical cross-entropy, EarlyStopping,
   ReduceLROnPlateau, ModelCheckpoint to keep the best validation epoch.
6. **Evaluation** — held-out test set with classification report and
   confusion matrix.

## Datasets

Place audio under `./data/`. Any sub-folder layout is fine — files are
discovered recursively.

- **RAVDESS** — https://zenodo.org/record/1188976 (Audio_Speech_Actors_01-24)
- **TESS** — https://tspace.library.utoronto.ca/handle/1807/24487

```text
data/
  Actor_01/03-01-05-01-01-01-01.wav   # RAVDESS (angry)
  Actor_02/...
  TESS/OAF_back_happy.wav             # TESS (happy)
```

## Quickstart

```bash
pip install -r requirements.txt
python main.py --epochs 50
python predict.py path\to\clip.wav
```

## Outputs (`artifacts/`)

- `emotion_model.keras` — best-checkpoint model
- `classes.npy` — label encoder classes
- `history.png` — train/val accuracy curves
- `confusion.png` — confusion matrix on the test set

## Notes

- Audio is trimmed at offset 0.5 s to skip the leading silence common in
  studio recordings, and capped at 3 s so all clips share a tensor shape.
- Class imbalance is mild on RAVDESS/TESS so plain cross-entropy is fine; if
  you mix corpora and observe imbalance, pass `class_weight=` to `model.fit`.
