"""Training entry point for the Brain Tumor MRI classifier.

Implements a two-phase transfer-learning strategy:

1. **Head warmup** - the pretrained backbone is frozen and only the
   classifier head is trained for a few epochs.
2. **Fine-tuning** - the top backbone blocks are unfrozen and the
   entire model is trained end-to-end at a lower learning rate.

Supports automatic mixed precision (when CUDA is available), an
LR scheduler, early stopping, best-model checkpointing, and
TensorBoard logging.

Usage:
    python -m src.train --model efficientnet_b0 --epochs 30
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src import config
from src.dataset import get_dataloaders
from src.metrics import compute_metrics, plot_training_curves
from src.model import build_model, freeze_backbone, unfreeze_top_layers
from src.utils import (
    EarlyStopping,
    count_trainable_parameters,
    get_logger,
    save_checkpoint,
    save_json,
    set_seed,
)

logger = get_logger(__name__, log_file=config.LOGS_DIR / "train.log")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
) -> Tuple[float, float]:
    """Run a single training epoch.

    Args:
        model: The model being trained.
        loader: Training data loader.
        criterion: Loss function.
        optimizer: Optimizer instance.
        device: Device to run computation on.
        scaler: Gradient scaler for mixed precision training.
        use_amp: Whether to use automatic mixed precision.

    Returns:
        A tuple of (average loss, accuracy) for the epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(loader, desc="Train", leave=False)
    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_NORM)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress_bar.set_postfix(loss=loss.item())

    return running_loss / total, correct / total


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    """Evaluate the model on a validation/test loader.

    Args:
        model: The model being evaluated.
        loader: Validation or test data loader.
        criterion: Loss function.
        device: Device to run computation on.

    Returns:
        A tuple of (average loss, accuracy, true labels, predicted labels).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels: List[int] = []
    all_predictions: List[int] = []

    progress_bar = tqdm(loader, desc="Valid", leave=False)
    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

    return running_loss / total, correct / total, all_labels, all_predictions


def run_phase(
    phase_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    num_epochs: int,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    early_stopping: EarlyStopping,
    history: Dict[str, List[float]],
    writer: SummaryWriter,
    epoch_offset: int,
    model_name: str,
    checkpoint_path: Path,
) -> int:
    """Run a full training phase (warmup or fine-tuning).

    Args:
        phase_name: Human-readable phase label, used in logs.
        model: The model being trained.
        train_loader: Training data loader.
        valid_loader: Validation data loader.
        criterion: Loss function.
        optimizer: Optimizer instance for this phase.
        scheduler: LR scheduler monitoring validation loss.
        num_epochs: Number of epochs to run in this phase.
        device: Device to run computation on.
        scaler: Gradient scaler for mixed precision training.
        use_amp: Whether to use automatic mixed precision.
        early_stopping: Shared early stopping controller.
        history: Shared training history dictionary, updated in place.
        writer: TensorBoard summary writer.
        epoch_offset: Global epoch count before this phase started.
        model_name: Name of the model architecture (for checkpoint metadata).
        checkpoint_path: Destination path for the best-model checkpoint.

    Returns:
        The updated global epoch count after this phase completes.
    """
    global_epoch = epoch_offset

    for local_epoch in range(1, num_epochs + 1):
        global_epoch += 1
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp
        )
        valid_loss, valid_acc, y_true, y_pred = validate(model, valid_loader, criterion, device)
        valid_metrics = compute_metrics(y_true, y_pred)

        scheduler.step(valid_loss)
        elapsed = time.time() - start_time

        logger.info(
            "[%s] Epoch %d/%d | train_loss=%.4f train_acc=%.4f | "
            "valid_loss=%.4f valid_acc=%.4f valid_f1=%.4f | %.1fs",
            phase_name,
            local_epoch,
            num_epochs,
            train_loss,
            train_acc,
            valid_loss,
            valid_acc,
            valid_metrics["f1"],
            elapsed,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["valid_loss"].append(valid_loss)
        history["valid_acc"].append(valid_acc)
        history["valid_f1"].append(valid_metrics["f1"])
        history["phase"].append(phase_name)

        writer.add_scalar("Loss/train", train_loss, global_epoch)
        writer.add_scalar("Loss/valid", valid_loss, global_epoch)
        writer.add_scalar("Accuracy/train", train_acc, global_epoch)
        writer.add_scalar("Accuracy/valid", valid_acc, global_epoch)
        writer.add_scalar("F1/valid", valid_metrics["f1"], global_epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], global_epoch)

        is_best = early_stopping.step(valid_loss)
        if is_best:
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=global_epoch,
                metrics={"valid_loss": valid_loss, "valid_acc": valid_acc, **valid_metrics},
                file_path=checkpoint_path,
                extra={"model_name": model_name, "class_names": config.CLASS_NAMES},
            )
            logger.info("New best model saved at epoch %d (valid_loss=%.4f)", global_epoch, valid_loss)

        if early_stopping.should_stop:
            logger.info("Early stopping triggered during %s phase.", phase_name)
            break

    return global_epoch


def main() -> None:
    """Parse CLI arguments and run the full two-phase training pipeline."""
    parser = argparse.ArgumentParser(description="Train the Brain Tumor MRI classifier.")
    parser.add_argument("--model", type=str, default=config.MODEL_NAME, choices=config.AVAILABLE_MODELS)
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--warmup-epochs", type=int, default=config.HEAD_WARMUP_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--fine-tune-lr", type=float, default=config.FINE_TUNE_LEARNING_RATE)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    config.ensure_directories()

    device = config.DEVICE
    use_amp = config.USE_AMP and device.type == "cuda"
    logger.info("Using device: %s | Mixed precision: %s", device, use_amp)

    checkpoint_path = config.get_checkpoint_path(args.model)
    history_path = config.get_history_path(args.model)

    train_loader, valid_loader, _ = get_dataloaders(batch_size=args.batch_size)

    model = build_model(model_name=args.model).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE, mode="min")
    writer = SummaryWriter(log_dir=str(config.TENSORBOARD_DIR / args.model))

    history: Dict[str, List[float]] = {
        "train_loss": [], "train_acc": [], "valid_loss": [], "valid_acc": [],
        "valid_f1": [], "phase": [],
    }

    # --- Phase 1: head warmup (frozen backbone) ------------------------- #
    freeze_backbone(model, model_name=args.model)
    logger.info("Phase 1 trainable parameters: %d", count_trainable_parameters(model))

    warmup_optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    warmup_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        warmup_optimizer, mode="min", factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
    )

    global_epoch = run_phase(
        phase_name="warmup",
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        criterion=criterion,
        optimizer=warmup_optimizer,
        scheduler=warmup_scheduler,
        num_epochs=args.warmup_epochs,
        device=device,
        scaler=scaler,
        use_amp=use_amp,
        early_stopping=early_stopping,
        history=history,
        writer=writer,
        epoch_offset=0,
        model_name=args.model,
        checkpoint_path=checkpoint_path,
    )

    # --- Phase 2: fine-tuning (unfreeze top blocks) ---------------------- #
    if not early_stopping.should_stop:
        unfreeze_top_layers(model, model_name=args.model, num_blocks=args.unfreeze_blocks)
        logger.info("Phase 2 trainable parameters: %d", count_trainable_parameters(model))

        fine_tune_optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.fine_tune_lr,
            weight_decay=config.WEIGHT_DECAY,
        )
        fine_tune_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            fine_tune_optimizer, mode="min", factor=config.LR_SCHEDULER_FACTOR,
            patience=config.LR_SCHEDULER_PATIENCE,
        )

        early_stopping.counter = 0
        remaining_epochs = max(args.epochs - args.warmup_epochs, 1)

        run_phase(
            phase_name="fine_tune",
            model=model,
            train_loader=train_loader,
            valid_loader=valid_loader,
            criterion=criterion,
            optimizer=fine_tune_optimizer,
            scheduler=fine_tune_scheduler,
            num_epochs=remaining_epochs,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            early_stopping=early_stopping,
            history=history,
            writer=writer,
            epoch_offset=global_epoch,
            model_name=args.model,
            checkpoint_path=checkpoint_path,
        )

    writer.close()
    save_json(history, history_path)
    plot_training_curves(history, save_path=config.PLOTS_DIR / f"training_curves_{args.model}.png")

    logger.info("Training complete. Best model saved to %s", checkpoint_path)


if __name__ == "__main__":
    main()
