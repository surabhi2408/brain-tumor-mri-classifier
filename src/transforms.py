"""Image transformation pipelines built with Albumentations.

Provides separate pipelines for training (with augmentation),
validation/testing (deterministic), and single-image inference,
all sharing the same resize dimensions and ImageNet normalization
statistics defined in ``config.py``.
"""

from __future__ import annotations

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2

from src import config


def get_train_transforms(image_size: int = config.IMAGE_SIZE) -> A.Compose:
    """Build the augmentation pipeline used during training.

    Args:
        image_size: Target height/width for the output image.

    Returns:
        An Albumentations ``Compose`` pipeline.
    """
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5, border_mode=0),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=10,
                border_mode=0,
                p=0.4,
            ),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(0.85, 1.0),
                p=0.3,
            ),
            A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_valid_transforms(image_size: int = config.IMAGE_SIZE) -> A.Compose:
    """Build the deterministic pipeline used for validation and testing.

    Args:
        image_size: Target height/width for the output image.

    Returns:
        An Albumentations ``Compose`` pipeline with no random augmentation.
    """
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_tta_transforms(image_size: int = config.IMAGE_SIZE) -> list[A.Compose]:
    """Build a small set of deterministic-ish pipelines for Test Time Augmentation.

    Each pipeline applies a different fixed transformation (identity,
    horizontal flip, slight rotation) so predictions can be averaged
    across multiple views of the same image.

    Args:
        image_size: Target height/width for the output image.

    Returns:
        A list of Albumentations ``Compose`` pipelines.
    """
    base = [
        A.Resize(height=image_size, width=image_size),
    ]
    variants = [
        [],
        [A.HorizontalFlip(p=1.0)],
        [A.Rotate(limit=(10, 10), p=1.0, border_mode=0)],
        [A.Rotate(limit=(-10, -10), p=1.0, border_mode=0)],
    ]

    pipelines = []
    for variant_ops in variants:
        pipelines.append(
            A.Compose(
                base
                + variant_ops
                + [
                    A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
                    ToTensorV2(),
                ]
            )
        )
    return pipelines


def denormalize_image(tensor_image: np.ndarray) -> np.ndarray:
    """Reverse ImageNet normalization for visualization purposes.

    Args:
        tensor_image: A ``(H, W, C)`` float array normalized with
            ImageNet mean/std.

    Returns:
        A ``(H, W, C)`` ``uint8`` array suitable for display with
        Matplotlib/OpenCV/Streamlit.
    """
    mean = np.array(config.IMAGENET_MEAN).reshape(1, 1, 3)
    std = np.array(config.IMAGENET_STD).reshape(1, 1, 3)
    image = (tensor_image * std) + mean
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return image
