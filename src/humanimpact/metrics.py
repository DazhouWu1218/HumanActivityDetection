from __future__ import annotations

import numpy as np
import torch


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int, class_names: list[str]):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        prediction = logits.argmax(dim=1)
        valid = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        encoded = self.num_classes * target[valid].to(torch.int64) + prediction[valid].to(torch.int64)
        counts = torch.bincount(encoded.cpu(), minlength=self.num_classes**2)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        matrix = self.confusion.numpy().astype(np.float64)
        true_positive = np.diag(matrix)
        false_positive = matrix.sum(axis=0) - true_positive
        false_negative = matrix.sum(axis=1) - true_positive
        union = true_positive + false_positive + false_negative
        support = matrix.sum(axis=1)
        iou = np.divide(true_positive, union, out=np.full_like(true_positive, np.nan), where=union > 0)
        predicted = true_positive + false_positive
        precision = np.divide(true_positive, predicted, out=np.full_like(true_positive, np.nan), where=predicted > 0)
        precision[(predicted == 0) & (support > 0)] = 0.0
        recall = np.divide(
            true_positive, true_positive + false_negative, out=np.full_like(true_positive, np.nan), where=(true_positive + false_negative) > 0
        )
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.full_like(true_positive, np.nan), where=(precision + recall) > 0)
        f1[(support > 0) & np.isnan(f1)] = 0.0
        per_class = {}
        for index, name in enumerate(self.class_names):
            per_class[name] = {
                "iou": float(iou[index]) if np.isfinite(iou[index]) else None,
                "f1": float(f1[index]) if np.isfinite(f1[index]) else None,
                "precision": float(precision[index]) if np.isfinite(precision[index]) else None,
                "recall": float(recall[index]) if np.isfinite(recall[index]) else None,
                "support_pixels": int(support[index]),
            }
        foreground_iou = iou[1:][np.isfinite(iou[1:])]
        foreground_f1 = f1[1:][np.isfinite(f1[1:])]
        return {
            "foreground_miou": float(foreground_iou.mean()) if len(foreground_iou) else 0.0,
            "macro_f1": float(foreground_f1.mean()) if len(foreground_f1) else 0.0,
            "per_class": per_class,
            "confusion_matrix": self.confusion.tolist(),
        }
