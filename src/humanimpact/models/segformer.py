from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import register_model


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PRETRAINED_CHECKPOINT = PROJECT_ROOT / "weights" / "pretrained" / "segformer-b2-ade512"
PROJECT_HF_CACHE = PROJECT_ROOT / "weights" / ".cache" / "huggingface"

# Keep any Hugging Face bookkeeping/downloads inside the project. Explicit
# environment settings still take precedence when a user wants another cache.
os.environ.setdefault("HF_HOME", str(PROJECT_HF_CACHE))


def _resolve_checkpoint(value: str | Path) -> str:
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    project_path = PROJECT_ROOT / path
    return str(project_path) if project_path.exists() else str(value)


class SegFormerSemanticWrapper(nn.Module):
    """Adapt a Hugging Face SegFormer to the framework's full-resolution logits API."""

    def __init__(self, config: dict):
        super().__init__()
        try:
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
        except ImportError as error:
            raise ImportError(
                "SegFormer requires transformers. Install it in the active environment with "
                "`python -m pip install 'transformers>=4.46,<5' safetensors`."
            ) from error

        in_channels = int(config.get("in_channels", 4))
        num_classes = int(config.get("num_classes", 4))
        checkpoint = _resolve_checkpoint(config.get("pretrained_checkpoint", DEFAULT_PRETRAINED_CHECKPOINT))
        pretrained = bool(config.get("pretrained", True))
        local_files_only = bool(config.get("local_files_only", False))
        labels = config.get("class_names") or [f"class_{index}" for index in range(num_classes)]
        id2label = {index: str(name) for index, name in enumerate(labels)}
        label2id = {name: index for index, name in id2label.items()}

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
                local_files_only=local_files_only,
            )
        else:
            model_config = SegformerConfig.from_pretrained(
                checkpoint,
                num_channels=in_channels,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
                local_files_only=local_files_only,
            )
            self.model = SegformerForSemanticSegmentation(model_config)

        self._adapt_input_channels(in_channels)

    def _adapt_input_channels(self, in_channels: int) -> None:
        projection = self.model.segformer.encoder.patch_embeddings[0].proj
        if projection.in_channels == in_channels:
            self.model.config.num_channels = in_channels
            return
        replacement = nn.Conv2d(
            in_channels,
            projection.out_channels,
            kernel_size=projection.kernel_size,
            stride=projection.stride,
            padding=projection.padding,
            dilation=projection.dilation,
            groups=projection.groups,
            bias=projection.bias is not None,
        )
        with torch.no_grad():
            copied = min(projection.in_channels, in_channels)
            replacement.weight[:, :copied] = projection.weight[:, :copied]
            if in_channels > projection.in_channels:
                mean_weight = projection.weight.mean(dim=1, keepdim=True)
                for channel in range(projection.in_channels, in_channels):
                    replacement.weight[:, channel : channel + 1] = mean_weight
            if projection.bias is not None:
                replacement.bias.copy_(projection.bias)
        self.model.segformer.encoder.patch_embeddings[0].proj = replacement
        self.model.config.num_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values=x).logits
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


@register_model("segformer_b2")
def build_segformer_b2(config: dict) -> nn.Module:
    return SegFormerSemanticWrapper(config)
