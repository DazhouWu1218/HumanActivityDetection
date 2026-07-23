from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

from . import register_model


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BACKBONE_PATH = PROJECT_ROOT / "weights" / "pretrained" / "resnet50-imagenet1k-v2.pth"


def _resolve_local_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@register_model("deeplabv3_resnet50")
def build_deeplabv3_resnet50(config: dict) -> nn.Module:
    in_channels = int(config.get("in_channels", 4))
    num_classes = int(config.get("num_classes", 5))
    pretrained = bool(config.get("pretrained_backbone", False))
    configured_path = config.get("pretrained_backbone_path", DEFAULT_BACKBONE_PATH)
    backbone_path = _resolve_local_path(configured_path)
    use_local_backbone = pretrained and backbone_path.is_file()
    backbone_weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained and not use_local_backbone else None
    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=backbone_weights,
        num_classes=num_classes,
        aux_loss=False,
    )
    if use_local_backbone:
        state_dict = torch.load(backbone_path, map_location="cpu", weights_only=True)
        incompatible = model.backbone.load_state_dict(state_dict, strict=False)
        unexpected = set(incompatible.unexpected_keys) - {"fc.weight", "fc.bias"}
        if incompatible.missing_keys or unexpected:
            raise RuntimeError(
                f"Unexpected ResNet-50 backbone state at {backbone_path}: "
                f"missing={incompatible.missing_keys}, unexpected={sorted(unexpected)}"
            )
    if in_channels != 3:
        old = model.backbone["conv1"]
        new = nn.Conv2d(
            in_channels,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )
        with torch.no_grad():
            channels_to_copy = min(3, in_channels)
            new.weight[:, :channels_to_copy] = old.weight[:, :channels_to_copy]
            if in_channels > 3:
                mean_weight = old.weight.mean(dim=1, keepdim=True)
                for channel in range(3, in_channels):
                    new.weight[:, channel : channel + 1] = mean_weight
        model.backbone["conv1"] = new
    return model
