"""Central configuration for the Brain Tumor Classifier project.

All paths, hyperparameters, and global constants used across the
training, evaluation, prediction, and Streamlit pipelines are defined
here so that every module shares a single source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import torch

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
TRAIN_DIR: Path = DATA_DIR / "train"
VALID_DIR: Path = DATA_DIR / "valid"
TEST_DIR: Path = DATA_DIR / "test"

SAVED_MODELS_DIR: Path = PROJECT_ROOT / "saved_models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CONFUSION_MATRIX_DIR: Path = OUTPUTS_DIR / "confusion_matrix"
PLOTS_DIR: Path = OUTPUTS_DIR / "plots"
GRADCAM_DIR: Path = OUTPUTS_DIR / "gradcam"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
TENSORBOARD_DIR: Path = LOGS_DIR / "tensorboard"

REQUIRED_DIRS: List[Path] = [
    DATA_DIR,
    TRAIN_DIR,
    VALID_DIR,
    TEST_DIR,
    SAVED_MODELS_DIR,
    OUTPUTS_DIR,
    CONFUSION_MATRIX_DIR,
    PLOTS_DIR,
    GRADCAM_DIR,
    PREDICTIONS_DIR,
    LOGS_DIR,
    TENSORBOARD_DIR,
]


def ensure_directories() -> None:
    """Create every directory required by the project if missing."""
    for directory in REQUIRED_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Class labels
# --------------------------------------------------------------------------- #

CLASS_NAMES: List[str] = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES: int = len(CLASS_NAMES)

CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

# --------------------------------------------------------------------------- #
# Image / preprocessing settings
# --------------------------------------------------------------------------- #

IMAGE_SIZE: int = 224
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# --------------------------------------------------------------------------- #
# Model settings
# --------------------------------------------------------------------------- #

AVAILABLE_MODELS: List[str] = ["efficientnet_b0", "resnet50", "densenet121"]
MODEL_NAME: str = "efficientnet_b0"
PRETRAINED: bool = True
DROPOUT_RATE: float = 0.3


def get_checkpoint_path(model_name: str = MODEL_NAME) -> Path:
    """Resolve the checkpoint file path for a given model architecture.

    Each architecture gets its own checkpoint file so that multiple
    trained models (e.g. for comparison) can coexist on disk.

    Args:
        model_name: One of ``AVAILABLE_MODELS``.

    Returns:
        Path to that architecture's best-checkpoint file.
    """
    return SAVED_MODELS_DIR / f"best_model_{model_name}.pth"


def get_history_path(model_name: str = MODEL_NAME) -> Path:
    """Resolve the training-history JSON path for a given model architecture.

    Args:
        model_name: One of ``AVAILABLE_MODELS``.

    Returns:
        Path to that architecture's training history file.
    """
    return SAVED_MODELS_DIR / f"training_history_{model_name}.json"


def get_onnx_path(model_name: str = MODEL_NAME) -> Path:
    """Resolve the ONNX export path for a given model architecture.

    Args:
        model_name: One of ``AVAILABLE_MODELS``.

    Returns:
        Path to that architecture's exported ONNX file.
    """
    return SAVED_MODELS_DIR / f"best_model_{model_name}.onnx"


# Default-model convenience aliases (kept for simple, single-model workflows).
BEST_MODEL_PATH: Path = get_checkpoint_path(MODEL_NAME)
TRAINING_HISTORY_PATH: Path = get_history_path(MODEL_NAME)
ONNX_MODEL_PATH: Path = get_onnx_path(MODEL_NAME)

# --------------------------------------------------------------------------- #
# Training hyperparameters
# --------------------------------------------------------------------------- #

BATCH_SIZE: int = 32
NUM_WORKERS: int = 4
NUM_EPOCHS: int = 30
HEAD_WARMUP_EPOCHS: int = 5
LEARNING_RATE: float = 1e-3
FINE_TUNE_LEARNING_RATE: float = 1e-5
WEIGHT_DECAY: float = 1e-4
EARLY_STOPPING_PATIENCE: int = 7
LR_SCHEDULER_PATIENCE: int = 3
LR_SCHEDULER_FACTOR: float = 0.5
GRADIENT_CLIP_NORM: float = 1.0
LABEL_SMOOTHING: float = 0.05

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #

RANDOM_SEED: int = 42

# --------------------------------------------------------------------------- #
# Device / hardware
# --------------------------------------------------------------------------- #

DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP: bool = torch.cuda.is_available()
PIN_MEMORY: bool = torch.cuda.is_available()

# --------------------------------------------------------------------------- #
# Grad-CAM settings
# --------------------------------------------------------------------------- #

GRADCAM_TARGET_LAYERS = {
    "efficientnet_b0": "features.8",
    "resnet50": "layer4",
    "densenet121": "features.norm5",
}

# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #

ENV_KAGGLE_DATASET_PATH: str = os.environ.get("BRAIN_TUMOR_DATASET_PATH", "")


@dataclass(frozen=True)
class TrainConfig:
    """Lightweight, importable snapshot of training-relevant settings."""

    model_name: str = MODEL_NAME
    num_classes: int = NUM_CLASSES
    image_size: int = IMAGE_SIZE
    batch_size: int = BATCH_SIZE
    num_epochs: int = NUM_EPOCHS
    learning_rate: float = LEARNING_RATE
    fine_tune_learning_rate: float = FINE_TUNE_LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    random_seed: int = RANDOM_SEED
    class_names: List[str] = field(default_factory=lambda: list(CLASS_NAMES))


if __name__ == "__main__":
    ensure_directories()
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Device: {DEVICE}")
    print(f"Classes: {CLASS_NAMES}")
