from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MulticlassDiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = 255, include_background: bool = False, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.include_background = include_background
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probabilities = logits.softmax(dim=1)
        valid = target != self.ignore_index
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        one_hot = F.one_hot(safe_target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid = valid[:, None].float()
        probabilities = probabilities * valid
        one_hot = one_hot * valid
        dims = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dims)
        denominator = probabilities.sum(dims) + one_hot.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        if not self.include_background:
            dice = dice[1:]
        return 1.0 - dice.mean()


class CombinedSegmentationLoss(nn.Module):
    def __init__(self, config: dict, num_classes: int, ignore_index: int):
        super().__init__()
        weights = config.get("class_weights")
        weight_tensor = torch.tensor(weights, dtype=torch.float32) if weights is not None else None
        if weight_tensor is not None and len(weight_tensor) != num_classes:
            raise ValueError("loss.class_weights must have num_classes values")
        self.cross_entropy = nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=ignore_index)
        self.dice = MulticlassDiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            include_background=bool(config.get("dice_include_background", False)),
        )
        self.ce_weight = float(config.get("cross_entropy_weight", 1.0))
        self.dice_weight = float(config.get("dice_weight", 1.0))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.cross_entropy(logits, target) + self.dice_weight * self.dice(logits, target)
