"""Evaluation metrics and plotting utilities.

Wraps scikit-learn metric computations (accuracy, precision, recall,
F1, confusion matrix, ROC/AUC) and Matplotlib plotting helpers for
training curves, confusion matrices, and ROC curves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "macro",
) -> Dict[str, float]:
    """Compute overall accuracy, precision, recall, and F1 score.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        average: Averaging strategy passed to scikit-learn (e.g. ``"macro"``).

    Returns:
        A dictionary with keys ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = config.CLASS_NAMES,
) -> str:
    """Generate a per-class precision/recall/F1 text report.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Human-readable names matching label indices.

    Returns:
        A formatted classification report string.
    """
    return classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = config.CLASS_NAMES,
) -> np.ndarray:
    """Compute the confusion matrix for predictions.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Human-readable names matching label indices.

    Returns:
        A ``(num_classes, num_classes)`` confusion matrix array.
    """
    return confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = config.CLASS_NAMES,
    save_path: Optional[Path] = None,
    normalize: bool = False,
) -> Path:
    """Plot and save a confusion matrix heatmap.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Human-readable names matching label indices.
        save_path: Destination file path. Defaults to a path inside
            ``config.CONFUSION_MATRIX_DIR``.
        normalize: Whether to normalize counts by true-class row totals.

    Returns:
        The path the figure was saved to.
    """
    cm = compute_confusion_matrix(y_true, y_pred, class_names)
    if normalize:
        cm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix" + (" (normalized)" if normalize else ""),
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fmt = ".2f" if normalize else "d"
    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()

    save_path = save_path or (config.CONFUSION_MATRIX_DIR / "confusion_matrix.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    logger.info("Saved confusion matrix to %s", save_path)
    return save_path


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str] = config.CLASS_NAMES,
    save_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Plot one-vs-rest ROC curves per class and report AUC scores.

    Args:
        y_true: Ground-truth integer labels.
        y_probs: Predicted class probabilities, shape ``(N, num_classes)``.
        class_names: Human-readable names matching label indices.
        save_path: Destination file path. Defaults to a path inside
            ``config.PLOTS_DIR``.

    Returns:
        A dictionary mapping each class name to its AUC score.
    """
    y_true_binarized = label_binarize(y_true, classes=list(range(len(class_names))))

    fig, ax = plt.subplots(figsize=(8, 7))
    auc_scores: Dict[str, float] = {}

    for idx, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_binarized[:, idx], y_probs[:, idx])
        roc_auc = auc(fpr, tpr)
        auc_scores[class_name] = float(roc_auc)
        ax.plot(fpr, tpr, label=f"{class_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="ROC Curves (One-vs-Rest)",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()

    save_path = save_path or (config.PLOTS_DIR / "roc_curves.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    logger.info("Saved ROC curves to %s", save_path)
    return auc_scores


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[Path] = None,
) -> Path:
    """Plot training/validation loss and accuracy curves over epochs.

    Args:
        history: Dictionary with keys ``train_loss``, ``valid_loss``,
            ``train_acc``, ``valid_acc`` (each a list of per-epoch values).
        save_path: Destination file path. Defaults to a path inside
            ``config.PLOTS_DIR``.

    Returns:
        The path the figure was saved to.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    epochs = range(1, len(history.get("train_loss", [])) + 1)

    axes[0].plot(epochs, history.get("train_loss", []), label="Train Loss")
    axes[0].plot(epochs, history.get("valid_loss", []), label="Validation Loss")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history.get("train_acc", []), label="Train Accuracy")
    axes[1].plot(epochs, history.get("valid_acc", []), label="Validation Accuracy")
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()

    save_path = save_path or (config.PLOTS_DIR / "training_curves.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    logger.info("Saved training curves to %s", save_path)
    return save_path
