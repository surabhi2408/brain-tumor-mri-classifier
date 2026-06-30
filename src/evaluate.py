"""Evaluation entry point for the Brain Tumor MRI classifier.

Loads a trained checkpoint, runs inference over the held-out test
set, and reports accuracy, precision, recall, F1, a full
classification report, a confusion matrix, and per-class ROC/AUC
curves. Also measures average per-image inference latency.

Usage:
    python -m src.evaluate --model efficientnet_b0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src import config
from src.dataset import BrainTumorDataset, get_dataloaders
from src.metrics import (
    compute_metrics,
    get_classification_report,
    plot_confusion_matrix,
    plot_roc_curves,
)
from src.model import build_model
from src.transforms import get_tta_transforms
from src.utils import get_logger, load_checkpoint, save_json

logger = get_logger(__name__, log_file=config.LOGS_DIR / "evaluate.log")


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run inference over an entire data loader.

    Args:
        model: A trained model in evaluation mode.
        loader: Data loader to iterate over (e.g. the test set).
        device: Device to run computation on.

    Returns:
        A tuple of:
            - ``y_true``: ground-truth integer labels, shape ``(N,)``.
            - ``y_pred``: predicted integer labels, shape ``(N,)``.
            - ``y_probs``: predicted class probabilities, shape ``(N, C)``.
            - ``avg_latency_ms``: average per-image inference time in milliseconds.
    """
    model.eval()
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    total_images = 0
    total_time = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)

        start = time.perf_counter()
        outputs = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        total_time += elapsed
        total_images += images.size(0)

        probs = F.softmax(outputs, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

        all_labels.extend(labels.tolist())
        all_preds.extend(preds.tolist())
        all_probs.append(probs)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_probs = np.concatenate(all_probs, axis=0)
    avg_latency_ms = (total_time / total_images) * 1000.0 if total_images else 0.0

    return y_true, y_pred, y_probs, avg_latency_ms


@torch.no_grad()
def run_inference_tta(
    model: nn.Module,
    root_dir: Path,
    device: torch.device,
    image_size: int = config.IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run Test Time Augmentation inference over a class-per-folder image directory.

    Each image is passed through several deterministic augmented views
    (identity, horizontal flip, +/-10 degree rotation) and the resulting
    softmax probabilities are averaged before taking the final prediction.

    Args:
        model: A trained model in evaluation mode.
        root_dir: Directory containing one subfolder per class (e.g. the test set).
        device: Device to run computation on.
        image_size: Target image size for the TTA pipelines.

    Returns:
        A tuple of:
            - ``y_true``: ground-truth integer labels, shape ``(N,)``.
            - ``y_pred``: predicted integer labels, shape ``(N,)``.
            - ``y_probs``: averaged predicted class probabilities, shape ``(N, C)``.
            - ``avg_latency_ms``: average per-image inference time in milliseconds.
    """
    model.eval()
    dataset = BrainTumorDataset(root_dir=root_dir, transform=None)
    pipelines = get_tta_transforms(image_size)

    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    total_images = 0
    total_time = 0.0

    for image_path, label in dataset.samples:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        start = time.perf_counter()
        probs_accum = np.zeros(len(dataset.class_names), dtype=np.float64)
        for pipeline in pipelines:
            tensor = pipeline(image=image_rgb)["image"].unsqueeze(0).to(device, non_blocking=True)
            logits = model(tensor)
            probs_accum += F.softmax(logits, dim=1).cpu().numpy()[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        total_time += elapsed
        total_images += 1

        probs = probs_accum / len(pipelines)
        all_labels.append(label)
        all_preds.append(int(np.argmax(probs)))
        all_probs.append(probs)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)
    avg_latency_ms = (total_time / total_images) * 1000.0 if total_images else 0.0

    return y_true, y_pred, y_probs, avg_latency_ms


def evaluate_model(
    model_name: str = config.MODEL_NAME,
    checkpoint_path: Path = None,
    batch_size: int = config.BATCH_SIZE,
    use_tta: bool = False,
) -> Dict:
    """Evaluate a trained checkpoint on the test set and persist all artifacts.

    Args:
        model_name: Architecture name used to build the model skeleton.
        checkpoint_path: Path to the trained checkpoint to load. Defaults
            to that architecture's checkpoint under ``saved_models/``.
        batch_size: Batch size used for the test data loader (ignored if
            ``use_tta`` is ``True``, since TTA evaluates one image at a time).
        use_tta: Whether to average predictions over multiple augmented
            views of each test image (Test Time Augmentation).

    Returns:
        A dictionary summarizing all computed metrics and artifact paths.
    """
    checkpoint_path = checkpoint_path or config.get_checkpoint_path(model_name)

    device = config.DEVICE
    model = build_model(model_name=model_name, pretrained=False).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, map_location=device)
    logger.info(
        "Loaded checkpoint from epoch %s with metrics: %s",
        checkpoint.get("epoch"),
        checkpoint.get("metrics"),
    )

    if use_tta:
        logger.info("Running evaluation with Test Time Augmentation enabled.")
        y_true, y_pred, y_probs, avg_latency_ms = run_inference_tta(model, config.TEST_DIR, device)
    else:
        _, _, test_loader = get_dataloaders(batch_size=batch_size)
        y_true, y_pred, y_probs, avg_latency_ms = run_inference(model, test_loader, device)

    overall_metrics = compute_metrics(y_true, y_pred)
    report_text = get_classification_report(y_true, y_pred)

    suffix = "_tta" if use_tta else ""
    cm_path = plot_confusion_matrix(
        y_true, y_pred, save_path=config.CONFUSION_MATRIX_DIR / f"test_confusion_matrix_{model_name}{suffix}.png"
    )
    cm_norm_path = plot_confusion_matrix(
        y_true, y_pred,
        save_path=config.CONFUSION_MATRIX_DIR / f"test_confusion_matrix_{model_name}{suffix}_normalized.png",
        normalize=True,
    )
    auc_scores = plot_roc_curves(
        y_true, y_probs, save_path=config.PLOTS_DIR / f"test_roc_curves_{model_name}{suffix}.png"
    )

    logger.info("Test metrics: %s", overall_metrics)
    logger.info("Average inference latency: %.2f ms/image", avg_latency_ms)
    logger.info("\n%s", report_text)

    summary = {
        "model_name": model_name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "tta": use_tta,
        "test_metrics": overall_metrics,
        "auc_scores": auc_scores,
        "avg_inference_latency_ms": avg_latency_ms,
        "classification_report": report_text,
        "confusion_matrix_path": str(cm_path),
        "confusion_matrix_normalized_path": str(cm_norm_path),
    }

    summary_path = config.PREDICTIONS_DIR / f"evaluation_summary_{model_name}{suffix}.json"
    save_json(summary, summary_path)
    logger.info("Saved evaluation summary to %s", summary_path)

    return summary


def main() -> None:
    """Parse CLI arguments and run evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a trained Brain Tumor MRI classifier.")
    parser.add_argument("--model", type=str, default=config.MODEL_NAME, choices=config.AVAILABLE_MODELS)
    parser.add_argument("--checkpoint", type=str, default=None, help="Defaults to saved_models/best_model_<model>.pth")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--tta", action="store_true", help="Enable Test Time Augmentation during evaluation.")
    args = parser.parse_args()

    config.ensure_directories()
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else config.get_checkpoint_path(args.model)
    evaluate_model(
        model_name=args.model,
        checkpoint_path=checkpoint_path,
        batch_size=args.batch_size,
        use_tta=args.tta,
    )


if __name__ == "__main__":
    main()
