"""Model factory for transfer-learning based brain tumor classification.

Supports three backbones (EfficientNet-B0, ResNet50, DenseNet121), all
exposed through a single ``build_model`` factory. Includes helpers to
freeze the pretrained backbone for head-only warmup training and to
selectively unfreeze the final blocks for fine-tuning.
"""

from __future__ import annotations

from typing import Iterable, List

import torch.nn as nn
from torchvision import models

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def _build_efficientnet_b0(num_classes: int, pretrained: bool, dropout_rate: float) -> nn.Module:
    """Construct an EfficientNet-B0 model with a custom classifier head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def _build_resnet50(num_classes: int, pretrained: bool, dropout_rate: float) -> nn.Module:
    """Construct a ResNet50 model with a custom classifier head."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_rate, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def _build_densenet121(num_classes: int, pretrained: bool, dropout_rate: float) -> nn.Module:
    """Construct a DenseNet121 model with a custom classifier head."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)

    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


_MODEL_BUILDERS = {
    "efficientnet_b0": _build_efficientnet_b0,
    "resnet50": _build_resnet50,
    "densenet121": _build_densenet121,
}

_BACKBONE_ATTR = {
    "efficientnet_b0": "features",
    "resnet50": None,  # ResNet has no single backbone attribute; handled explicitly.
    "densenet121": "features",
}


def build_model(
    model_name: str = config.MODEL_NAME,
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = config.PRETRAINED,
    dropout_rate: float = config.DROPOUT_RATE,
) -> nn.Module:
    """Build a transfer-learning model for brain tumor classification.

    Args:
        model_name: One of ``config.AVAILABLE_MODELS``.
        num_classes: Number of output classes.
        pretrained: Whether to load ImageNet-pretrained weights.
        dropout_rate: Dropout probability applied before the final linear layer.

    Returns:
        A ``torch.nn.Module`` ready for training or inference.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """
    if model_name not in _MODEL_BUILDERS:
        raise ValueError(
            f"Unsupported model_name {model_name!r}. "
            f"Choose from {list(_MODEL_BUILDERS.keys())}"
        )

    logger.info("Building model: %s (pretrained=%s)", model_name, pretrained)
    model = _MODEL_BUILDERS[model_name](num_classes, pretrained, dropout_rate)
    return model


def freeze_backbone(model: nn.Module, model_name: str = config.MODEL_NAME) -> None:
    """Freeze all backbone parameters, leaving only the classifier head trainable.

    Args:
        model: The model returned by ``build_model``.
        model_name: One of ``config.AVAILABLE_MODELS``, used to locate the head.
    """
    head_modules = _get_head_modules(model, model_name)

    for param in model.parameters():
        param.requires_grad = False

    for head in head_modules:
        for param in head.parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Backbone frozen. Trainable parameters (head only): %d", trainable)


def unfreeze_top_layers(
    model: nn.Module,
    model_name: str = config.MODEL_NAME,
    num_blocks: int = 2,
) -> None:
    """Unfreeze the last few backbone blocks for fine-tuning, plus the head.

    Args:
        model: The model returned by ``build_model``.
        model_name: One of ``config.AVAILABLE_MODELS``.
        num_blocks: Number of trailing backbone blocks to unfreeze.
    """
    head_modules = _get_head_modules(model, model_name)
    for head in head_modules:
        for param in head.parameters():
            param.requires_grad = True

    if model_name in ("efficientnet_b0", "densenet121"):
        backbone = getattr(model, _BACKBONE_ATTR[model_name])
        blocks: List[nn.Module] = list(backbone.children())
        for block in blocks[-num_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    elif model_name == "resnet50":
        resnet_layers = [model.layer1, model.layer2, model.layer3, model.layer4]
        for layer in resnet_layers[-num_blocks:]:
            for param in layer.parameters():
                param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Unfroze top %d backbone block(s) of %s. Trainable parameters: %d",
        num_blocks,
        model_name,
        trainable,
    )


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze every parameter in the model.

    Args:
        model: The model whose parameters should all become trainable.
    """
    for param in model.parameters():
        param.requires_grad = True
    logger.info("All model parameters unfrozen.")


def _get_head_modules(model: nn.Module, model_name: str) -> Iterable[nn.Module]:
    """Return the classifier head module(s) for the given architecture.

    Args:
        model: The model instance.
        model_name: One of ``config.AVAILABLE_MODELS``.

    Returns:
        An iterable of submodules that make up the classification head.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """
    if model_name == "efficientnet_b0":
        return [model.classifier]
    if model_name == "resnet50":
        return [model.fc]
    if model_name == "densenet121":
        return [model.classifier]
    raise ValueError(f"Unsupported model_name {model_name!r}")


def get_target_layer(model: nn.Module, model_name: str = config.MODEL_NAME) -> nn.Module:
    """Resolve the convolutional layer used as the Grad-CAM target.

    Args:
        model: The model instance.
        model_name: One of ``config.AVAILABLE_MODELS``.

    Returns:
        The target ``nn.Module`` layer for Grad-CAM hook registration.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """
    if model_name == "efficientnet_b0":
        return model.features[-1]
    if model_name == "resnet50":
        return model.layer4[-1]
    if model_name == "densenet121":
        return model.features.norm5
    raise ValueError(f"Unsupported model_name {model_name!r}")


if __name__ == "__main__":
    for name in config.AVAILABLE_MODELS:
        net = build_model(model_name=name)
        freeze_backbone(net, model_name=name)
        print(f"{name}: built successfully.")
