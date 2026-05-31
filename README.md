# CodeAlpha — Machine Learning Internship Tasks

End-to-end implementations of all four CodeAlpha Machine Learning internship
projects, each isolated in its own folder so it can be pushed as an
independent `CodeAlpha_<ProjectName>` GitHub repository as required by the
internship instructions.

| # | Task                              | Folder                                  | Approach                                |
| - | --------------------------------- | --------------------------------------- | --------------------------------------- |
| 1 | Credit Scoring Model              | `CodeAlpha_CreditScoring/`              | LogReg / Tree / Random Forest / GBM     |
| 2 | Speech Emotion Recognition        | `CodeAlpha_EmotionRecognition/`         | MFCC + 2D-CNN (Keras)                   |
| 3 | Handwritten Character Recognition | `CodeAlpha_HandwrittenCharacterRecognition/` | CNN on MNIST / EMNIST-letters       |
| 4 | Disease Prediction                | `CodeAlpha_DiseasePrediction/`          | LogReg / SVM / Random Forest / XGBoost  |

Every project follows the same shape so reviewers can navigate consistently:

```text
CodeAlpha_<Project>/
├── main.py            # train + evaluate + save artifacts
├── predict.py         # inference on new inputs (where applicable)
├── tests/             # smoke tests of the data + training pipeline
├── requirements.txt
├── README.md          # detailed write-up for that task
└── artifacts/         # populated after running main.py (metrics, plots, models)
```

## Per-task quickstart

### 1. Credit Scoring
```powershell
cd CodeAlpha_CreditScoring
pip install -r requirements.txt
python main.py
python predict.py
```

### 2. Speech Emotion Recognition
Download RAVDESS or TESS `.wav` files into `CodeAlpha_EmotionRecognition\data\`,
then:
```powershell
cd CodeAlpha_EmotionRecognition
pip install -r requirements.txt
python main.py --epochs 50
python predict.py path\to\clip.wav
```

### 3. Handwritten Character Recognition
```powershell
cd CodeAlpha_HandwrittenCharacterRecognition
pip install -r requirements.txt
python main.py --dataset mnist --epochs 15
python main.py --dataset emnist_letters --epochs 20
```

### 4. Disease Prediction
```powershell
cd CodeAlpha_DiseasePrediction
pip install -r requirements.txt
python main.py --dataset all
```

## Design principles applied across all four projects

- **Reproducibility** — every project pins a `RANDOM_STATE = 42` and uses
  stratified splits + stratified K-fold CV.
- **No leakage** — preprocessing is wired through scikit-learn `Pipeline`
  objects so scaling and encoding never see test data.
- **Honest evaluation** — CV is computed on the training fold only; the
  held-out test fold is reported separately. Multiple metrics are reported
  (precision, recall, F1, ROC-AUC) — accuracy alone is misleading on
  imbalanced classes.
- **Class imbalance handled** — `class_weight="balanced"` or equivalent is
  used wherever the positive class is the minority.
- **Persisted artifacts** — every `main.py` writes its trained model,
  metrics CSV, ROC/confusion plots, and any helper artifacts (label
  encoders, label arrays) to `artifacts/` for easy submission.
- **Inference scripts** — separate `predict.py` files demonstrate end-to-end
  use of the saved model, which is what reviewers usually want to see.

## Submission checklist (from the CodeAlpha brief)

- [ ] Push each task to its own GitHub repo named `CodeAlpha_<ProjectName>`
- [ ] Record a short LinkedIn video walkthrough per project, tagging
      `@CodeAlpha`, with the GitHub link
- [ ] Submit the form for each completed task
