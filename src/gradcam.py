"""Grad-CAM explainability utilities.

Wraps the ``pytorch-grad-cam`` library to produce class-activation
heatmaps that highlight the MRI regions most responsible for a given
prediction. Used by both ``predict.py`` and the Streamlit app to
generate visual explanations for biomedical interpretability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src import config
from src.model import get_target_layer
from src.utils import get_logger

logger = get_logger(__name__)


class GradCAMExplainer:
    """Generates Grad-CAM heatmaps for a trained classification model."""

    def __init__(self, model: nn.Module, model_name: str = config.MODEL_NAME) -> None:
        """Initialize the explainer with a model and its Grad-CAM target layer.

        Args:
            model: A trained model in evaluation mode.
            model_name: Architecture name, used to resolve the target
                convolutional layer for hook registration.
        """
        self.model = model
        self.model_name = model_name
        self.model.eval()

        target_layer = get_target_layer(model, model_name)
        self.cam = GradCAM(model=self.model, target_layers=[target_layer])

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_image_rgb: np.ndarray,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a Grad-CAM heatmap overlay for a single image.

        Args:
            input_tensor: Preprocessed image tensor, shape ``(1, C, H, W)``,
                normalized with ImageNet statistics.
            original_image_rgb: The original RGB image as a ``float32``
                array in ``[0, 1]``, shape ``(H, W, 3)``, matching the
                spatial size of ``input_tensor``.
            target_class: Class index to explain. If ``None``, the
                model's predicted class is used.

        Returns:
            A tuple of:
                - ``heatmap``: raw grayscale activation map, shape ``(H, W)``.
                - ``overlay``: RGB heatmap overlaid on the original image,
                  shape ``(H, W, 3)``, ``uint8``.
        """
        targets = None
        if target_class is not None:
            targets = [ClassifierOutputTarget(target_class)]

        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)
        heatmap = grayscale_cam[0]

        overlay = show_cam_on_image(original_image_rgb, heatmap, use_rgb=True)
        return heatmap, overlay

    def save(
        self,
        overlay: np.ndarray,
        file_name: str,
        output_dir: Path = config.GRADCAM_DIR,
    ) -> Path:
        """Save a Grad-CAM overlay image to disk.

        Args:
            overlay: RGB overlay image array, ``uint8``.
            file_name: Output file name (without directory).
            output_dir: Directory to save the image into.

        Returns:
            The full path the image was saved to.
        """
        import cv2

        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / file_name

        bgr_overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(save_path), bgr_overlay)

        logger.info("Saved Grad-CAM visualization to %s", save_path)
        return save_path

    def close(self) -> None:
        """Release hooks registered on the model by the underlying CAM object."""
        self.cam.activations_and_grads.release()


def generate_gradcam_overlay(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    original_image_rgb: np.ndarray,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """Convenience function to generate a single Grad-CAM overlay.

    Args:
        model: A trained model in evaluation mode.
        model_name: Architecture name, used to resolve the target layer.
        input_tensor: Preprocessed image tensor, shape ``(1, C, H, W)``.
        original_image_rgb: Original RGB image, ``float32`` in ``[0, 1]``.
        target_class: Class index to explain. Defaults to the predicted class.

    Returns:
        The RGB heatmap overlay image, ``uint8``.
    """
    explainer = GradCAMExplainer(model, model_name)
    try:
        _, overlay = explainer.generate(input_tensor, original_image_rgb, target_class)
    finally:
        explainer.close()
    return overlay
