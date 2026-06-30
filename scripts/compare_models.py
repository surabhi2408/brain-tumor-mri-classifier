"""Compare trained backbones (EfficientNet-B0, ResNet50, DenseNet121).

Evaluates every architecture that has a saved checkpoint on the test
set and produces a single leaderboard covering accuracy, precision,
recall, F1, parameter count, on-disk model size, and average
per-image inference latency. Useful for picking a deployment model
that balances accuracy against compute/memory budget.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --models efficientnet_b0 resnet50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.dataset import get_dataloaders  # noqa: E402
from src.evaluate import run_inference  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.model import build_model  # noqa: E402
from src.utils import (  # noqa: E402
    count_trainable_parameters,
    get_logger,
    get_model_size_mb,
    load_checkpoint,
    save_json,
)

logger = get_logger(__name__)


def compare_models(model_names: List[str], batch_size: int = config.BATCH_SIZE) -> pd.DataFrame:
    """Evaluate each model with an available checkpoint and build a leaderboard.

    Args:
        model_names: Architecture names to compare.
        batch_size: Batch size used for the shared test data loader.

    Returns:
        A ``pandas.DataFrame`` leaderboard sorted by F1 score (descending).
    """
    device = config.DEVICE
    _, _, test_loader = get_dataloaders(batch_size=batch_size)

    rows: List[Dict] = []

    for model_name in model_names:
        checkpoint_path = config.get_checkpoint_path(model_name)
        if not checkpoint_path.exists():
            logger.warning("Skipping %s: no checkpoint found at %s", model_name, checkpoint_path)
            continue

        logger.info("Evaluating %s...", model_name)
        model = build_model(model_name=model_name, pretrained=False).to(device)
        load_checkpoint(checkpoint_path, model, map_location=device)
        model.eval()

        y_true, y_pred, _, avg_latency_ms = run_inference(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)

        total_params = sum(p.numel() for p in model.parameters())

        rows.append(
            {
                "model": model_name,
                "accuracy": round(metrics["accuracy"], 4),
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "total_params_millions": round(total_params / 1e6, 2),
                "trainable_params_millions": round(count_trainable_parameters(model) / 1e6, 2),
                "model_size_mb": round(get_model_size_mb(model), 2),
                "avg_inference_latency_ms": round(avg_latency_ms, 3),
            }
        )

    if not rows:
        raise RuntimeError(
            "No checkpoints found for any requested model. Train at least one "
            "model first with `python -m src.train --model <name>`."
        )

    leaderboard = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    return leaderboard


def save_leaderboard(leaderboard: pd.DataFrame) -> None:
    """Persist the leaderboard as CSV, Markdown, and JSON artifacts.

    Args:
        leaderboard: The comparison DataFrame produced by ``compare_models``.
    """
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = config.PREDICTIONS_DIR / "model_comparison.csv"
    leaderboard.to_csv(csv_path, index=False)

    markdown_path = config.PREDICTIONS_DIR / "model_comparison.md"
    markdown_path.write_text(leaderboard.to_markdown(index=False), encoding="utf-8")

    save_json(leaderboard.to_dict(orient="records"), config.PREDICTIONS_DIR / "model_comparison.json")

    logger.info("Saved model comparison to %s, %s, and model_comparison.json", csv_path, markdown_path)


def main() -> None:
    """Parse CLI arguments and run the model comparison."""
    parser = argparse.ArgumentParser(description="Compare trained Brain Tumor MRI classifier backbones.")
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=config.AVAILABLE_MODELS,
        choices=config.AVAILABLE_MODELS,
        help="Subset of architectures to compare.",
    )
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    config.ensure_directories()
    leaderboard = compare_models(args.models, batch_size=args.batch_size)
    save_leaderboard(leaderboard)

    print("\nModel Comparison Leaderboard\n")
    print(leaderboard.to_string(index=False))


if __name__ == "__main__":
    main()
