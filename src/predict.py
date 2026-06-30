"""Single-image prediction script for the Brain Tumor MRI classifier.

Loads a trained checkpoint, classifies a single MRI image, and
reports the predicted class, confidence score, the full per-class
probability distribution, and a Grad-CAM explanation heatmap.

Usage:
    python -m src.predict --image path/to/scan.jpg --model efficientnet_b0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config
from src.gradcam import GradCAMExplainer
from src.model import build_model
from src.transforms import get_tta_transforms, get_valid_transforms
from src.utils import get_logger, load_checkpoint

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    """Container for a single-image prediction outcome."""

    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    gradcam_overlay: Optional[np.ndarray] = None
    gradcam_path: Optional[Path] = None


def load_image_rgb(image_path: Path) -> np.ndarray:
    """Read an image file and convert it to RGB.

    Args:
        image_path: Path to the image file.

    Returns:
        An RGB ``uint8`` array, shape ``(H, W, 3)``.

    Raises:
        FileNotFoundError: If the image cannot be read.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess_image(
    image_rgb: np.ndarray,
    image_size: int = config.IMAGE_SIZE,
) -> tuple[torch.Tensor, np.ndarray]:
    """Prepare an RGB image for model inference and Grad-CAM overlay.

    Args:
        image_rgb: Original RGB image, ``uint8``.
        image_size: Target size for resizing.

    Returns:
        A tuple of:
            - ``input_tensor``: normalized batch tensor, shape ``(1, C, H, W)``.
            - ``resized_float_rgb``: resized image as ``float32`` in ``[0, 1]``,
              used as the background for Grad-CAM overlays.
    """
    transform = get_valid_transforms(image_size)
    transformed = transform(image=image_rgb)
    input_tensor = transformed["image"].unsqueeze(0)

    resized = cv2.resize(image_rgb, (image_size, image_size))
    resized_float_rgb = resized.astype(np.float32) / 255.0

    return input_tensor, resized_float_rgb


def predict_probabilities_tta(
    model: nn.Module,
    image_rgb: np.ndarray,
    image_size: int = config.IMAGE_SIZE,
    device: torch.device = config.DEVICE,
) -> np.ndarray:
    """Average softmax probabilities over several augmented views of an image.

    Args:
        model: A trained model in evaluation mode.
        image_rgb: Original RGB image, ``uint8``.
        image_size: Target size for resizing.
        device: Device to run inference on.

    Returns:
        Averaged per-class probabilities, shape ``(num_classes,)``.
    """
    pipelines = get_tta_transforms(image_size)
    probs_accum = np.zeros(config.NUM_CLASSES, dtype=np.float64)

    with torch.no_grad():
        for pipeline in pipelines:
            tensor = pipeline(image=image_rgb)["image"].unsqueeze(0).to(device)
            logits = model(tensor)
            probs_accum += F.softmax(logits, dim=1).cpu().numpy()[0]

    return probs_accum / len(pipelines)


def load_model_for_inference(
    model_name: str = config.MODEL_NAME,
    checkpoint_path: Optional[Path] = None,
    device: torch.device = config.DEVICE,
) -> nn.Module:
    """Build a model and load trained weights for inference.

    Args:
        model_name: Architecture name used to build the model skeleton.
        checkpoint_path: Path to the trained checkpoint.
        device: Device to load the model onto.

    Returns:
        The model in evaluation mode, ready for inference.
    """
    checkpoint_path = checkpoint_path or config.get_checkpoint_path(model_name)
    model = build_model(model_name=model_name, pretrained=False).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()
    return model


def predict(
    image_path: Path,
    model: Optional[nn.Module] = None,
    model_name: str = config.MODEL_NAME,
    checkpoint_path: Optional[Path] = None,
    generate_gradcam: bool = True,
    save_gradcam: bool = True,
    use_tta: bool = False,
    device: torch.device = config.DEVICE,
) -> PredictionResult:
    """Run end-to-end prediction (and optional Grad-CAM) on a single image.

    Args:
        image_path: Path to the MRI image to classify.
        model: An already-loaded model. If ``None``, one is built and
            loaded from ``checkpoint_path``.
        model_name: Architecture name, used both to build the model
            (if not supplied) and to resolve the Grad-CAM target layer.
        checkpoint_path: Path to the trained checkpoint. Defaults to
            that architecture's checkpoint under ``saved_models/``.
        generate_gradcam: Whether to compute a Grad-CAM heatmap.
        save_gradcam: Whether to persist the heatmap to ``outputs/gradcam/``.
        use_tta: Whether to average predictions over multiple augmented
            views of the image (Test Time Augmentation).
        device: Device to run inference on.

    Returns:
        A populated ``PredictionResult``.
    """
    if model is None:
        model = load_model_for_inference(model_name, checkpoint_path, device)

    image_rgb = load_image_rgb(image_path)
    input_tensor, resized_float_rgb = preprocess_image(image_rgb)
    input_tensor = input_tensor.to(device)

    if use_tta:
        probabilities = predict_probabilities_tta(model, image_rgb, device=device)
    else:
        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = F.softmax(logits, dim=1).cpu().numpy()[0]

    predicted_idx = int(np.argmax(probabilities))
    predicted_class = config.CLASS_NAMES[predicted_idx]
    confidence = float(probabilities[predicted_idx])

    class_probabilities = {
        config.CLASS_DISPLAY_NAMES[name]: float(prob)
        for name, prob in zip(config.CLASS_NAMES, probabilities)
    }

    result = PredictionResult(
        predicted_class=config.CLASS_DISPLAY_NAMES[predicted_class],
        confidence=confidence,
        class_probabilities=class_probabilities,
    )

    if generate_gradcam:
        explainer = GradCAMExplainer(model, model_name)
        try:
            _, overlay = explainer.generate(input_tensor, resized_float_rgb, predicted_idx)
            result.gradcam_overlay = overlay

            if save_gradcam:
                file_name = f"{image_path.stem}_gradcam.png"
                result.gradcam_path = explainer.save(overlay, file_name)
        finally:
            explainer.close()

    logger.info(
        "Prediction for %s: %s (confidence=%.4f)",
        image_path.name,
        result.predicted_class,
        result.confidence,
    )
    return result


def main() -> None:
    """Parse CLI arguments and run prediction on a single image."""
    parser = argparse.ArgumentParser(description="Predict the tumor class for a single MRI image.")
    parser.add_argument("--image", type=str, required=True, help="Path to the MRI image.")
    parser.add_argument("--model", type=str, default=config.MODEL_NAME, choices=config.AVAILABLE_MODELS)
    parser.add_argument("--checkpoint", type=str, default=None, help="Defaults to saved_models/best_model_<model>.pth")
    parser.add_argument("--no-gradcam", action="store_true", help="Skip Grad-CAM generation.")
    parser.add_argument("--tta", action="store_true", help="Enable Test Time Augmentation.")
    args = parser.parse_args()

    config.ensure_directories()
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else config.get_checkpoint_path(args.model)

    result = predict(
        image_path=Path(args.image),
        model_name=args.model,
        checkpoint_path=checkpoint_path,
        generate_gradcam=not args.no_gradcam,
        use_tta=args.tta,
    )

    print(f"\nPredicted class : {result.predicted_class}")
    print(f"Confidence      : {result.confidence * 100:.2f}%")
    print("\nClass probabilities:")
    for class_name, prob in sorted(result.class_probabilities.items(), key=lambda x: -x[1]):
        print(f"  {class_name:<20s}: {prob * 100:6.2f}%")

    if result.gradcam_path:
        print(f"\nGrad-CAM saved to: {result.gradcam_path}")


if __name__ == "__main__":
    main()
