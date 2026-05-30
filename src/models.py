"""Model definitions for EfficientNet-B0 transfer learning."""

from __future__ import annotations

from typing import Dict

from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_efficientnet_b0(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """Build EfficientNet-B0 with ImageNet1K weights.

    The pretrained feature extractor is frozen by default. The classifier head is
    replaced and remains trainable for the target dataset.
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total": total, "trainable": trainable}
