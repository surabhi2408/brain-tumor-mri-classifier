"""PyTorch ``Dataset`` and ``DataLoader`` utilities for the Brain Tumor MRI dataset.

Expects a directory layout of::

    data/
        train/
            glioma/
            meningioma/
            notumor/
            pituitary/
        valid/
            ...
        test/
            ...

Each class subfolder contains MRI images for that class. Images are
read with OpenCV (BGR -> RGB) and passed through an Albumentations
pipeline supplied by the caller.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src import config
from src.transforms import get_train_transforms, get_valid_transforms
from src.utils import get_logger

logger = get_logger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class BrainTumorDataset(Dataset):
    """Loads brain MRI images from a class-per-folder directory structure."""

    def __init__(
        self,
        root_dir: Path,
        class_names: List[str] = config.CLASS_NAMES,
        transform: Optional[Callable] = None,
    ) -> None:
        """Initialize the dataset by indexing every image on disk.

        Args:
            root_dir: Directory containing one subfolder per class
                (e.g. ``data/train``).
            class_names: Ordered list of class folder names. The index
                of each name becomes its integer label.
            transform: An Albumentations ``Compose`` pipeline applied
                to each loaded image.

        Raises:
            FileNotFoundError: If ``root_dir`` does not exist.
            RuntimeError: If no images are found under ``root_dir``.
        """
        self.root_dir = Path(root_dir)
        self.class_names = class_names
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.transform = transform

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        self.samples: List[Tuple[Path, int]] = self._index_samples()

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {self.root_dir}")

        logger.info(
            "Loaded %d samples from %s across %d classes",
            len(self.samples),
            self.root_dir,
            len(class_names),
        )

    def _index_samples(self) -> List[Tuple[Path, int]]:
        """Walk the root directory and collect (image_path, label) pairs.

        Returns:
            A list of tuples pairing each image path with its integer label.
        """
        samples: List[Tuple[Path, int]] = []

        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                logger.warning("Class directory missing, skipping: %s", class_dir)
                continue

            label = self.class_to_idx[class_name]
            for file_path in sorted(class_dir.rglob("*")):
                if file_path.suffix.lower() in IMAGE_EXTENSIONS:
                    samples.append((file_path, label))

        return samples

    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """Load and transform a single sample.

        Args:
            index: Index of the sample to retrieve.

        Returns:
            A tuple of (transformed image tensor, integer label).

        Raises:
            ValueError: If the image at the resolved path cannot be read.
        """
        image_path, label = self.samples[index]

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]
        else:
            image = torch.from_numpy(np.transpose(image, (2, 0, 1))).float()

        return image, label

    def get_class_distribution(self) -> dict:
        """Compute the number of samples per class.

        Returns:
            A dictionary mapping class name to sample count.
        """
        counts = {name: 0 for name in self.class_names}
        for _, label in self.samples:
            counts[self.class_names[label]] += 1
        return counts


def get_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    image_size: int = config.IMAGE_SIZE,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/valid/test ``DataLoader`` instances.

    Args:
        batch_size: Number of samples per batch.
        num_workers: Number of subprocesses used for data loading.
        image_size: Target image size for resizing/normalization.

    Returns:
        A tuple of ``(train_loader, valid_loader, test_loader)``.
    """
    train_dataset = BrainTumorDataset(
        root_dir=config.TRAIN_DIR,
        transform=get_train_transforms(image_size),
    )
    valid_dataset = BrainTumorDataset(
        root_dir=config.VALID_DIR,
        transform=get_valid_transforms(image_size),
    )
    test_dataset = BrainTumorDataset(
        root_dir=config.TEST_DIR,
        transform=get_valid_transforms(image_size),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
        drop_last=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
    )

    return train_loader, valid_loader, test_loader


if __name__ == "__main__":
    config.ensure_directories()
    train_loader, valid_loader, test_loader = get_dataloaders()
    print(f"Train batches: {len(train_loader)}")
    print(f"Valid batches: {len(valid_loader)}")
    print(f"Test batches: {len(test_loader)}")
