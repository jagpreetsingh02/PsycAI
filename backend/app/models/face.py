"""Face expert — torchvision EfficientNet-B0, head swapped as in
`ml/train_face_effnet.py`.

Built with `weights=None`: the ImageNet initialisation is irrelevant here
because every parameter is overwritten by `face_effb0_best.pth`, and skipping
it keeps startup offline and fast.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import efficientnet_b0


def build_face_model(n_classes: int) -> nn.Module:
    """EfficientNet-B0 with `classifier[1]` re-fitted to `n_classes`."""
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """The layer Grad-CAM hooks — `model.features[-1]`, per the training script."""
    return model.features[-1]
