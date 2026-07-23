from __future__ import annotations

import copy
import math
from collections import OrderedDict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .data import RasterWindowDataset, read_manifest, remap_manifest_anchor_classes, validate_scene_files
from .engine import autocast_context, extract_logits
from .models import build_model


LABEL_COLORS = [
    (0.0, 0.0, 0.0, 0.0),
    (1.0, 0.82, 0.0, 0.58),
    (0.0, 0.82, 1.0, 0.58),
    (1.0, 0.12, 0.05, 0.58),
    (0.9, 0.0, 0.9, 0.58),
]


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _select_validation_rows(
    frame: pd.DataFrame,
    data_config: dict,
    num_tiles: int,
    num_classes: int,
    seed: int,
    min_target_pixels: int,
) -> pd.DataFrame:
    validation = frame[frame["split"] == "val"].copy()
    if validation.empty:
        raise ValueError("Manifest contains no validation samples")
    foreground_classes = list(range(1, num_classes))
    per_class, remainder = divmod(num_tiles, len(foreground_classes))
    pieces = []
    selected_ids: set[str] = set()
    root = Path(data_config["root"])
    label_template = data_config.get("label_template", "labels/scene_{scene_id}_label.tif")
    label_lut = np.arange(256, dtype=np.int64)
    for source, target in data_config.get("label_remap", {}).items():
        label_lut[int(source)] = int(target)
    handles: OrderedDict[str, rasterio.io.DatasetReader] = OrderedDict()

    def target_pixel_count(row, class_code: int) -> int:
        label_path = root / label_template.format(scene_id=str(row.scene_id))
        key = str(label_path)
        handle = handles.pop(key, None) or rasterio.open(label_path)
        handles[key] = handle
        while len(handles) > 8:
            handles.popitem(last=False)[1].close()
        window = Window(int(row.col_off), int(row.row_off), int(row.width), int(row.height))
        label = label_lut[handle.read(1, window=window)]
        return int(np.count_nonzero(label == class_code))

    try:
        for offset, class_code in enumerate(foreground_classes):
            requested = per_class + (1 if offset < remainder else 0)
            candidates = validation[validation["anchor_class"] == class_code].copy()
            candidates["target_pixels"] = [
                target_pixel_count(row, class_code) for row in candidates.itertuples()
            ]
            eligible = candidates[candidates["target_pixels"] >= min_target_pixels]
            if len(eligible) < requested:
                eligible = candidates[candidates["target_pixels"] > 0]
            if len(eligible) < requested:
                raise ValueError(
                    f"Class {class_code} has only {len(eligible)} validation tiles with target pixels; "
                    f"{requested} were requested"
                )
            sampled = eligible.sample(n=requested, replace=False, random_state=seed + class_code).copy()
            sampled["selection_class"] = class_code
            pieces.append(sampled)
            selected_ids.update(sampled["sample_id"].astype(str))
    finally:
        for handle in handles.values():
            handle.close()
    selected = pd.concat(pieces, ignore_index=True) if pieces else validation.iloc[0:0].copy()
    if len(selected) < num_tiles:
        remaining = validation[~validation["sample_id"].astype(str).isin(selected_ids)]
        take = min(num_tiles - len(selected), len(remaining))
        sampled = remaining.sample(n=take, replace=False, random_state=seed + 1000).copy()
        sampled["selection_class"] = sampled["anchor_class"]
        selected = pd.concat([selected, sampled], ignore_index=True)
    if len(selected) < num_tiles:
        raise ValueError(f"Requested {num_tiles} validation tiles but only {len(selected)} are available")
    return selected.sample(frac=1.0, random_state=seed + 2000).reset_index(drop=True)


def _tile_foreground_miou(prediction: np.ndarray, target: np.ndarray, num_classes: int, ignore_index: int) -> float:
    valid = target != ignore_index
    values = []
    for class_code in range(1, num_classes):
        pred_class = (prediction == class_code) & valid
        target_class = (target == class_code) & valid
        union = np.count_nonzero(pred_class | target_class)
        if union:
            values.append(np.count_nonzero(pred_class & target_class) / union)
    return float(np.mean(values)) if values else float("nan")


def _overlay_labels(axis, rgb: np.ndarray, labels: np.ndarray, cmap: ListedColormap, ignore_index: int) -> None:
    axis.imshow(rgb)
    display = labels.astype(np.float32)
    display[(labels == 0) | (labels == ignore_index)] = np.nan
    axis.imshow(display, cmap=cmap, vmin=0, vmax=len(LABEL_COLORS) - 1, interpolation="nearest")
    axis.axis("off")


def generate_validation_visualizations(
    checkpoint_path: str | Path,
    output_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    num_tiles: int = 40,
    tiles_per_figure: int = 8,
    seed: int = 42,
    min_target_pixels: int = 64,
    device_name: str = "auto",
) -> list[Path]:
    checkpoint_path = Path(checkpoint_path)
    device = choose_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = copy.deepcopy(checkpoint["config"])
    if manifest_path is not None:
        config["data"]["manifest"] = str(manifest_path)
    config["model"]["pretrained_backbone"] = False
    class_names = list(config["classes"])
    num_classes = len(class_names)
    ignore_index = int(config.get("ignore_index", 255))
    if num_classes > len(LABEL_COLORS):
        raise ValueError(f"Visualization supports at most {len(LABEL_COLORS)} classes, got {num_classes}")

    frame = read_manifest(Path(config["data"]["manifest"]))
    frame = remap_manifest_anchor_classes(frame, config["data"])
    selected = _select_validation_rows(
        frame,
        config["data"],
        num_tiles,
        num_classes,
        seed,
        min_target_pixels,
    )
    validate_scene_files(selected, config["data"])
    dataset = RasterWindowDataset(selected, config["data"], augment=False)
    batch_size = min(int(config.get("loader", {}).get("val_batch_size", 8)), tiles_per_figure)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    model = build_model(config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    amp_mode = str(config.get("train", {}).get("amp", "bf16" if device.type == "cuda" else "none")).lower()
    if amp_mode == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp_mode = "fp16"
    records = []
    cursor = 0
    with torch.no_grad():
        for images, masks, _ in loader:
            images_device = images.to(device, non_blocking=True)
            with autocast_context(device, amp_mode):
                predictions = extract_logits(model(images_device)).argmax(dim=1)
            predictions = predictions.cpu().numpy()
            masks = masks.numpy()
            images = images.numpy()
            for batch_index in range(len(images)):
                row = selected.iloc[cursor]
                scene_id = str(row["scene_id"])
                if dataset.normalization == "scene":
                    mean, std = dataset.scene_stats[scene_id]
                else:
                    mean, std = dataset.mean, dataset.std
                mean = np.asarray(mean, dtype=np.float32).reshape(-1)
                std = np.asarray(std, dtype=np.float32).reshape(-1)
                rgb = images[batch_index, :3] * std[:3, None, None] + mean[:3, None, None]
                rgb = np.clip(rgb.transpose(1, 2, 0), 0.0, 1.0)
                target = masks[batch_index]
                prediction = predictions[batch_index]
                records.append(
                    {
                        "rgb": rgb,
                        "target": target,
                        "prediction": prediction,
                        "sample_id": str(row["sample_id"]),
                        "scene_id": str(row["scene_id"]),
                        "reserve_id": str(row.get("reserve_id", "")),
                        "anchor_class": int(row["anchor_class"]),
                        "target_pixels": int(row.get("target_pixels", 0)),
                        "tile_foreground_miou": _tile_foreground_miou(
                            prediction, target, num_classes, ignore_index
                        ),
                    }
                )
                cursor += 1

    destination = Path(output_dir) if output_dir is not None else checkpoint_path.parent / "valid_tiles"
    destination.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(LABEL_COLORS[:num_classes])
    legend = [
        Patch(facecolor=LABEL_COLORS[index], edgecolor="none", label=class_names[index])
        for index in range(1, num_classes)
    ]
    output_paths = []
    groups = math.ceil(len(records) / tiles_per_figure)
    selection_rows = []
    for group_index in range(groups):
        group = records[group_index * tiles_per_figure : (group_index + 1) * tiles_per_figure]
        rows = math.ceil(len(group) / 2)
        figure, axes = plt.subplots(rows, 6, figsize=(18, rows * 4.6), constrained_layout=True)
        axes = np.atleast_2d(axes)
        for slot, record in enumerate(group):
            row_index = slot // 2
            column_start = (slot % 2) * 3
            rgb_axis, truth_axis, prediction_axis = axes[row_index, column_start : column_start + 3]
            rgb_axis.imshow(record["rgb"])
            rgb_axis.axis("off")
            class_name = class_names[record["anchor_class"]]
            score = record["tile_foreground_miou"]
            rgb_axis.set_title(f"{class_name} | {record['sample_id']}\nRGB")
            _overlay_labels(truth_axis, record["rgb"], record["target"], cmap, ignore_index)
            truth_axis.set_title("Ground truth")
            masked_prediction = record["prediction"].copy()
            masked_prediction[record["target"] == ignore_index] = ignore_index
            _overlay_labels(prediction_axis, record["rgb"], masked_prediction, cmap, ignore_index)
            prediction_axis.set_title(f"Prediction | tile mIoU={score:.3f}")
            selection_rows.append(
                {
                    "figure": group_index + 1,
                    "slot": slot + 1,
                    "sample_id": record["sample_id"],
                    "scene_id": record["scene_id"],
                    "reserve_id": record["reserve_id"],
                    "anchor_class": record["anchor_class"],
                    "anchor_class_name": class_name,
                    "target_pixels": record["target_pixels"],
                    "tile_foreground_miou": score,
                }
            )
        for slot in range(len(group), rows * 2):
            row_index = slot // 2
            column_start = (slot % 2) * 3
            for axis in axes[row_index, column_start : column_start + 3]:
                axis.axis("off")
        figure.suptitle(
            f"Validation predictions | {checkpoint_path.parent.name} | best epoch {int(checkpoint['epoch']) + 1} | "
            f"group {group_index + 1}/{groups}",
            fontsize=15,
        )
        figure.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False)
        output_path = destination / f"valid_tiles_{group_index + 1:02d}.png"
        figure.savefig(output_path, dpi=130)
        plt.close(figure)
        output_paths.append(output_path)

    pd.DataFrame(selection_rows).to_csv(destination / "selection.csv", index=False, encoding="utf-8-sig")
    return output_paths
