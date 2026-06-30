"""General-purpose utilities shared across the project.

Includes reproducibility helpers, logging setup, checkpoint
save/load utilities, an early-stopping controller, and small
formatting helpers used by the training, evaluation, and
prediction pipelines.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from src import config


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Seed all relevant RNGs for reproducible results.

    Args:
        seed: The seed value to apply to Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Create (or fetch) a configured logger.

    Args:
        name: Logger name, typically ``__name__`` of the caller.
        log_file: Optional file path to also write logs to disk.

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger


class EarlyStopping:
    """Stops training when a monitored metric stops improving."""

    def __init__(self, patience: int = config.EARLY_STOPPING_PATIENCE, mode: str = "min") -> None:
        """Initialize the early stopping controller.

        Args:
            patience: Number of epochs to wait without improvement.
            mode: ``"min"`` if lower metric values are better (e.g. loss),
                ``"max"`` if higher values are better (e.g. accuracy).
        """
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")

        self.patience = patience
        self.mode = mode
        self.best_score: Optional[float] = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, current_score: float) -> bool:
        """Update internal state with the latest metric value.

        Args:
            current_score: The metric value observed this epoch.

        Returns:
            ``True`` if this epoch's score is the best seen so far.
        """
        is_improvement = (
            self.best_score is None
            or (self.mode == "min" and current_score < self.best_score)
            or (self.mode == "max" and current_score > self.best_score)
        )

        if is_improvement:
            self.best_score = current_score
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    metrics: Dict[str, float],
    file_path: Path,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist a training checkpoint to disk.

    Args:
        model: The model whose state should be saved.
        optimizer: The optimizer whose state should be saved, if any.
        epoch: The current epoch number.
        metrics: A dictionary of metric values to store alongside weights.
        file_path: Destination path for the checkpoint file.
        extra: Any additional metadata to include (e.g. model name).
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: Dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        checkpoint.update(extra)

    torch.save(checkpoint, file_path)


def load_checkpoint(
    file_path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load a checkpoint from disk into the given model (and optimizer).

    Args:
        file_path: Path to the checkpoint file.
        model: Model instance to load weights into.
        optimizer: Optional optimizer instance to restore state into.
        map_location: Device to map tensors to during loading.

    Returns:
        The raw checkpoint dictionary (useful for reading metadata).

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {file_path}")

    checkpoint = torch.load(file_path, map_location=map_location or config.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


def save_json(data: Dict[str, Any], file_path: Path) -> None:
    """Save a dictionary as a pretty-printed JSON file.

    Args:
        data: The dictionary to serialize.
        file_path: Destination path for the JSON file.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_json(file_path: Path) -> Dict[str, Any]:
    """Load a dictionary from a JSON file.

    Args:
        file_path: Path to the JSON file.

    Returns:
        The deserialized dictionary.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found at: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_trainable_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model.

    Args:
        model: The model to inspect.

    Returns:
        Total number of parameters with ``requires_grad=True``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: nn.Module) -> float:
    """Estimate the in-memory size of a model's parameters and buffers.

    Args:
        model: The model to measure.

    Returns:
        The approximate model size in megabytes.
    """
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_bytes + buffer_bytes) / (1024 ** 2)
