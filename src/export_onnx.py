"""ONNX export utility for trained Brain Tumor MRI classifiers.

Exports a trained PyTorch checkpoint to the ONNX format for
cross-platform / edge deployment, and verifies that the exported
graph produces numerically equivalent outputs via ONNX Runtime.

Usage:
    python -m src.export_onnx --model efficientnet_b0
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src import config
from src.model import build_model
from src.utils import get_logger, get_model_size_mb, load_checkpoint

logger = get_logger(__name__)


def export_to_onnx(
    model_name: str = config.MODEL_NAME,
    checkpoint_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    image_size: int = config.IMAGE_SIZE,
    opset_version: int = 17,
    device: torch.device = config.DEVICE,
) -> Path:
    """Export a trained checkpoint to an ONNX file.

    Args:
        model_name: Architecture name used to build the model skeleton.
        checkpoint_path: Path to the trained checkpoint. Defaults to
            that architecture's checkpoint under ``saved_models/``.
        output_path: Destination ``.onnx`` file path. Defaults to
            that architecture's path under ``saved_models/``.
        image_size: Spatial size of the dummy input used for tracing.
        opset_version: ONNX opset version to target.
        device: Device used to build/run the model prior to export.

    Returns:
        The path the ONNX file was saved to.
    """
    checkpoint_path = checkpoint_path or config.get_checkpoint_path(model_name)
    output_path = output_path or config.get_onnx_path(model_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_model(model_name=model_name, pretrained=False).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()

    dummy_input = torch.randn(1, 3, image_size, image_size, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    pytorch_size_mb = get_model_size_mb(model)
    onnx_size_mb = output_path.stat().st_size / (1024 ** 2)

    logger.info("Exported ONNX model to %s", output_path)
    logger.info("PyTorch model size: %.2f MB | ONNX model size: %.2f MB", pytorch_size_mb, onnx_size_mb)

    _verify_onnx_output(model, dummy_input, output_path)

    return output_path


def _verify_onnx_output(
    torch_model: torch.nn.Module,
    dummy_input: torch.Tensor,
    onnx_path: Path,
    atol: float = 1e-4,
) -> None:
    """Verify that the ONNX export produces outputs close to the PyTorch model.

    Args:
        torch_model: The original PyTorch model in evaluation mode.
        dummy_input: The same dummy input tensor used for tracing.
        onnx_path: Path to the exported ONNX file.
        atol: Absolute tolerance for the output comparison.

    Raises:
        RuntimeError: If the ONNX and PyTorch outputs diverge beyond ``atol``.
    """
    import onnxruntime as ort

    with torch.no_grad():
        torch_output = torch_model(dummy_input).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_output = session.run(None, {"input": dummy_input.cpu().numpy()})[0]

    if not np.allclose(torch_output, onnx_output, atol=atol):
        max_diff = np.abs(torch_output - onnx_output).max()
        raise RuntimeError(
            f"ONNX output diverges from PyTorch output beyond tolerance "
            f"(max diff={max_diff:.6f}, atol={atol})."
        )

    logger.info("ONNX export verified: outputs match PyTorch within atol=%s", atol)


def main() -> None:
    """Parse CLI arguments and run ONNX export."""
    parser = argparse.ArgumentParser(description="Export a trained Brain Tumor MRI classifier to ONNX.")
    parser.add_argument("--model", type=str, default=config.MODEL_NAME, choices=config.AVAILABLE_MODELS)
    parser.add_argument("--checkpoint", type=str, default=None, help="Defaults to saved_models/best_model_<model>.pth")
    parser.add_argument("--output", type=str, default=None, help="Defaults to saved_models/best_model_<model>.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    config.ensure_directories()
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    output_path = Path(args.output) if args.output else None

    export_to_onnx(
        model_name=args.model,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        opset_version=args.opset,
    )


if __name__ == "__main__":
    main()
