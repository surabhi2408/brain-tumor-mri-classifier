# 🧠 Brain Tumor MRI Classifier

A production-quality, end-to-end deep learning system for classifying brain MRI
scans into four categories — **Glioma**, **Meningioma**, **Pituitary Tumor**,
and **No Tumor** — built with **PyTorch**, **torchvision**, and **Explainable AI
(Grad-CAM)**, served through a **Streamlit** web application.

> ⚠️ **Disclaimer:** This project is intended for research, education, and
> portfolio purposes only. It is **not** a certified medical device and must
> not be used for real clinical diagnosis.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Folder Structure](#-folder-structure)
- [Installation](#-installation)
- [Dataset Setup](#-dataset-setup)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Prediction (CLI)](#-prediction-cli)
- [Streamlit Application](#-streamlit-application)
- [Explainable AI — Grad-CAM](#-explainable-ai--grad-cam)
- [Results](#-results)
- [Future Improvements](#-future-improvements)
- [Screenshots](#-screenshots)

---

## 🔍 Overview

This project implements a complete MRI tumor classification pipeline:

1. **Transfer learning** on EfficientNet-B0 / ResNet50 / DenseNet121,
   pretrained on ImageNet.
2. A **two-phase training strategy** — head warmup with a frozen backbone,
   followed by fine-tuning of the top backbone blocks.
3. **Albumentations**-based augmentation tuned for grayscale-like MRI scans.
4. Rigorous **evaluation** (accuracy, precision, recall, F1, ROC/AUC,
   confusion matrices).
5. **Grad-CAM** explainability so predictions are interpretable, not a black
   box — critical for biomedical imaging applications.
6. A polished **Streamlit** demo app for interactive inference.

---

## ✨ Features

- 🔁 Swappable backbones: EfficientNet-B0, ResNet50, DenseNet121
- 🎯 Two-phase transfer learning (freeze → fine-tune) with differential
  learning rates
- ⚡ Automatic Mixed Precision (AMP) training on CUDA
- 📉 `ReduceLROnPlateau` learning rate scheduling
- 🛑 Early stopping with best-checkpoint persistence
- 📊 Full evaluation suite: accuracy, precision, recall, F1, classification
  report, confusion matrix, per-class ROC curves and AUC
- 🔥 Grad-CAM heatmaps highlighting tumor-relevant regions
- 🖥️ Streamlit web app with probability charts and Grad-CAM visualization
- 📈 TensorBoard logging of loss/accuracy/F1/learning rate
- ⏱️ Inference latency benchmarking
- 🧱 Clean, modular, fully type-hinted, documented Python codebase

---

## 📁 Folder Structure

```
BrainTumorClassifier/
│
├── data/
│   ├── train/                  # train/<class_name>/*.jpg
│   ├── valid/                  # valid/<class_name>/*.jpg
│   └── test/                   # test/<class_name>/*.jpg
│
├── notebooks/                  # exploratory analysis notebooks
│
├── src/
│   ├── config.py                # paths, hyperparameters, constants
│   ├── dataset.py                # PyTorch Dataset + DataLoader factory
│   ├── transforms.py             # Albumentations pipelines
│   ├── model.py                  # model factory + freeze/unfreeze logic
│   ├── train.py                  # two-phase training loop
│   ├── evaluate.py               # test-set evaluation + reporting
│   ├── predict.py                # single-image inference
│   ├── gradcam.py                # Grad-CAM explainability
│   ├── metrics.py                # metrics + plotting utilities
│   └── utils.py                  # logging, seeding, checkpoints
│
├── saved_models/                # best_model_<arch>.pth, training_history_<arch>.json
│
├── outputs/
│   ├── confusion_matrix/
│   ├── plots/                    # training curves, ROC curves
│   ├── gradcam/                  # saved Grad-CAM heatmaps
│   └── predictions/               # evaluation summaries (JSON)
│
├── app.py                        # Streamlit application
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠 Installation

**Prerequisites:** Python 3.11+, pip, and (optionally) a CUDA-capable GPU.

```bash
# 1. Clone / navigate to the project
cd BrainTumorClassifier

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 📦 Dataset Setup

This project uses the **Kaggle Brain Tumor MRI Dataset**
(4 classes: glioma, meningioma, pituitary, notumor).

1. Download the dataset from Kaggle.
2. Arrange it into the following structure under `data/`:

```
data/
├── train/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
├── valid/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── test/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

> If the dataset only ships with `train`/`test` splits, carve out a `valid`
> split (e.g. 10–15% of `train`) before training.

Folder names **must** match `config.CLASS_NAMES`:
`["glioma", "meningioma", "notumor", "pituitary"]`.

---

## 🚀 Training

Train with the default model (EfficientNet-B0):

```bash
python -m src.train
```

Customize the run:

```bash
python -m src.train \
    --model resnet50 \
    --epochs 30 \
    --warmup-epochs 5 \
    --batch-size 32 \
    --lr 1e-3 \
    --fine-tune-lr 1e-5 \
    --unfreeze-blocks 2
```

This will:

- Run **Phase 1** (frozen backbone, classifier-head warmup)
- Run **Phase 2** (fine-tune top backbone blocks at a lower LR)
- Apply early stopping on validation loss
- Save the best checkpoint to `saved_models/best_model_<model_name>.pth`
- Save training history to `saved_models/training_history_<model_name>.json`
- Save loss/accuracy curves to `outputs/plots/training_curves_<model_name>.png`
- Log metrics to TensorBoard under `logs/tensorboard/<model_name>/`

View TensorBoard:

```bash
tensorboard --logdir logs/tensorboard
```

---

## 📊 Evaluation

Evaluate the best checkpoint on the held-out test set:

```bash
python -m src.evaluate --model efficientnet_b0
```

Produces:

- Accuracy, precision, recall, F1 (`outputs/predictions/evaluation_summary_*.json`)
- Full classification report
- Confusion matrix (raw + normalized) in `outputs/confusion_matrix/`
- Per-class ROC curves + AUC in `outputs/plots/test_roc_curves.png`
- Average per-image inference latency

---

## 🔮 Prediction (CLI)

Classify a single MRI image from the command line:

```bash
python -m src.predict --image path/to/scan.jpg --model efficientnet_b0
```

Outputs the predicted class, confidence score, full per-class probability
breakdown, and saves a Grad-CAM overlay to `outputs/gradcam/`.

---

## 🖥 Streamlit Application

Launch the interactive demo:

```bash
streamlit run app.py
```

The app provides:

- MRI image upload + preview
- One-click prediction
- Predicted label with confidence score
- Interactive class-probability bar chart
- Side-by-side Grad-CAM heatmap visualization
- Sidebar model selector, model metadata, and test-set performance metrics

---

## 🔥 Explainable AI — Grad-CAM

Every prediction (via `predict.py`, `evaluate.py`-adjacent tooling, or the
Streamlit app) can be paired with a **Grad-CAM** heatmap that highlights the
spatial regions of the MRI scan that most influenced the model's decision —
an essential transparency tool for biomedical imaging applications. Heatmaps
are generated via the `pytorch-grad-cam` library, targeting the final
convolutional block of the selected backbone, and saved under
`outputs/gradcam/`.

---

## 📈 Results

> Populate this section after training on your dataset. Example format:

| Model            | Accuracy | Precision | Recall | F1 Score | Params |
|------------------|---------:|----------:|-------:|---------:|-------:|
| EfficientNet-B0  |    —     |     —     |   —    |    —     |  5.3M  |
| ResNet50         |    —     |     —     |   —    |    —     | 25.6M  |
| DenseNet121      |    —     |     —     |   —    |    —     |  8.0M  |

Training curves, confusion matrices, and ROC curves are saved automatically
to `outputs/plots/` and `outputs/confusion_matrix/` after each run.

---

## 🎁 Bonus Features

**Test Time Augmentation (TTA)** — average predictions across several
augmented views of an image for a more robust result:

```bash
python -m src.evaluate --model efficientnet_b0 --tta
python -m src.predict --image path/to/scan.jpg --tta
```

The Streamlit app also exposes a "Use Test Time Augmentation" checkbox.

**Model comparison** — evaluate every architecture with a saved checkpoint
and produce a single leaderboard (accuracy/precision/recall/F1, parameter
count, model size, inference latency):

```bash
python -m src.train --model efficientnet_b0
python -m src.train --model resnet50
python -m src.train --model densenet121
python scripts/compare_models.py
```

Results are saved to `outputs/predictions/model_comparison.{csv,md,json}`.

**ONNX export** — export a trained checkpoint for cross-platform deployment
(verified against the PyTorch output via ONNX Runtime):

```bash
python -m src.export_onnx --model efficientnet_b0
```

**Docker** — containerize and run the Streamlit app:

```bash
docker build -t brain-tumor-classifier .
docker run -p 8501:8501 -v "$(pwd)/saved_models:/app/saved_models" brain-tumor-classifier
```

> Note: each architecture now saves to its own checkpoint file
> (`saved_models/best_model_<model_name>.pth`) so multiple trained models can
> coexist for comparison and side-by-side use in the Streamlit app.

---

## 🔭 Future Improvements

- [ ] Cross-validation across patient-level splits to reduce leakage risk
- [ ] Integration of Vision Transformer (ViT) backbones
- [ ] Multi-modal fusion (T1/T2/FLAIR sequences)
- [ ] CI pipeline (lint + unit tests) on every push

---

## 🖼 Screenshots

> Add screenshots of the Streamlit app here once available.

```
outputs/screenshots/upload_view.png
outputs/screenshots/prediction_view.png
outputs/screenshots/gradcam_view.png
```

---

## 📄 License

This project is released for educational and research purposes.
