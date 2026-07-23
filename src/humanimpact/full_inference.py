from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds, transform as window_transform

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .engine import autocast_context, extract_logits
from .models import build_model


CLASS_RGB = {
    0: (0, 0, 0, 0),
    1: (255, 209, 0, 180),
    2: (0, 209, 255, 180),
    3: (255, 31, 13, 180),
    255: (100, 100, 100, 0),
}


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _integer_crop_window(src: rasterio.io.DatasetReader, bounds: tuple[float, float, float, float]) -> Window:
    raw = from_bounds(*bounds, transform=src.transform)
    col_off = max(0, int(math.floor(raw.col_off)))
    row_off = max(0, int(math.floor(raw.row_off)))
    col_end = min(src.width, int(math.ceil(raw.col_off + raw.width)))
    row_end = min(src.height, int(math.ceil(raw.row_off + raw.height)))
    if col_end <= col_off or row_end <= row_off:
        raise ValueError("Boundary does not intersect raster")
    return Window(col_off, row_off, col_end - col_off, row_end - row_off)


def _positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    values = list(range(0, length - patch_size + 1, stride))
    final = length - patch_size
    if values[-1] != final:
        values.append(final)
    return values


def _normalization(config: dict, bands: int) -> tuple[np.ndarray, np.ndarray]:
    mode = str(config.get("normalization", "global")).lower()
    if mode == "none":
        return np.zeros((bands, 1, 1), np.float32), np.ones((bands, 1, 1), np.float32)
    if mode == "global":
        mean = np.asarray(config.get("mean", [0.5] * bands), dtype=np.float32)[:, None, None]
        std = np.asarray(config.get("std", [0.25] * bands), dtype=np.float32)[:, None, None]
        return mean, std
    raise ValueError(
        "Full inference on unseen imagery supports normalization 'none' or 'global'. "
        "Per-scene normalization requires external scene statistics."
    )


def _stretch_rgb(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    sample = image[:3, ::8, ::8]
    sample_valid = valid[::8, ::8]
    values = sample[:, sample_valid]
    if values.shape[1] < 100:
        values = image[:3, valid]
    low = np.percentile(values, 2, axis=1)[:, None, None]
    high = np.percentile(values, 98, axis=1)[:, None, None]
    scaled = np.clip((image[:3] - low) / np.maximum(high - low, 1.0), 0.0, 1.0)
    rgb = (scaled.transpose(1, 2, 0) * 255.0).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def _write_overview(
    output_path: Path,
    rgb: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    class_names: list[str],
    title: str,
    max_dimension: int,
) -> None:
    scale = min(1.0, max_dimension / max(rgb.shape[:2]))
    target_size = (max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale)))
    rgb_small = np.asarray(Image.fromarray(rgb).resize(target_size, Image.Resampling.BILINEAR))
    prediction_small = np.asarray(
        Image.fromarray(prediction).resize(target_size, Image.Resampling.NEAREST)
    )
    valid_small = np.asarray(
        Image.fromarray(valid.astype(np.uint8) * 255).resize(target_size, Image.Resampling.NEAREST)
    ) > 0

    overlay = rgb_small.copy().astype(np.float32)
    class_map = np.zeros_like(rgb_small)
    for code in range(1, len(class_names)):
        selected = (prediction_small == code) & valid_small
        color = np.asarray(CLASS_RGB[code][:3], dtype=np.float32)
        overlay[selected] = 0.45 * overlay[selected] + 0.55 * color
        class_map[selected] = color.astype(np.uint8)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    class_map[~valid_small] = 0

    figure, axes = plt.subplots(1, 3, figsize=(21, 7), constrained_layout=True)
    axes[0].imshow(rgb_small)
    axes[0].set_title("RGB (2–98% display stretch)")
    axes[1].imshow(overlay)
    axes[1].set_title("Prediction overlay")
    axes[2].imshow(class_map)
    axes[2].set_title("Predicted foreground")
    for axis in axes:
        axis.axis("off")
    legend = [
        Patch(facecolor=np.asarray(CLASS_RGB[code][:3]) / 255.0, label=class_names[code])
        for code in range(1, len(class_names))
    ]
    figure.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False)
    figure.suptitle(title, fontsize=13)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def compare_prediction_rasters(
    prediction_paths: list[Path], output_dir: Path, class_names: list[str], max_dimension: int
) -> dict | None:
    """Compare two colocated predictions after nearest-neighbor grid alignment."""
    if len(prediction_paths) != 2:
        return None
    first_path, second_path = prediction_paths
    with rasterio.open(first_path) as first, rasterio.open(second_path) as second:
        first_values = first.read(1)
        second_values = np.full(first_values.shape, 255, dtype=np.uint8)
        reproject(
            source=rasterio.band(second, 1),
            destination=second_values,
            src_transform=second.transform,
            src_crs=second.crs,
            dst_transform=first.transform,
            dst_crs=first.crs,
            src_nodata=255,
            dst_nodata=255,
            resampling=Resampling.nearest,
        )
        valid = (first_values != 255) & (second_values != 255)
        if not np.any(valid):
            return None
        agreement = np.full(first_values.shape, 255, dtype=np.uint8)
        exact = first_values == second_values
        agreement[valid & exact & (first_values == 0)] = 0
        agreement[valid & exact & (first_values != 0)] = 1
        agreement[valid & ~exact] = 2
        agreement_path = output_dir / "cross_sensor_agreement.tif"
        profile = first.profile.copy()
        profile.update(nodata=255, compress="ZSTD", predictor=2)
        with rasterio.open(agreement_path, "w", **profile) as dst:
            dst.write(agreement, 1)
            dst.write_colormap(
                1,
                {
                    0: (50, 50, 50, 255),
                    1: (40, 210, 90, 255),
                    2: (255, 50, 40, 255),
                    255: (0, 0, 0, 0),
                },
            )

        confusion = np.bincount(
            len(class_names) * first_values[valid].astype(np.int64) + second_values[valid].astype(np.int64),
            minlength=len(class_names) ** 2,
        ).reshape(len(class_names), len(class_names))
        union_foreground = valid & ((first_values != 0) | (second_values != 0))
        per_class = {}
        for code, name in enumerate(class_names[1:], 1):
            first_class = (first_values == code) & valid
            second_class = (second_values == code) & valid
            intersection = int(np.count_nonzero(first_class & second_class))
            union = int(np.count_nonzero(first_class | second_class))
            per_class[name] = {
                "intersection_pixels": intersection,
                "union_pixels": union,
                "cross_sensor_iou": intersection / union if union else None,
            }

        scale = min(1.0, max_dimension / max(first_values.shape))
        target_size = (
            max(1, round(first_values.shape[1] * scale)),
            max(1, round(first_values.shape[0] * scale)),
        )
        arrays = [first_values, second_values, agreement]
        small = [
            np.asarray(Image.fromarray(values).resize(target_size, Image.Resampling.NEAREST)) for values in arrays
        ]
        first_rgb = np.zeros((*small[0].shape, 3), dtype=np.uint8)
        second_rgb = np.zeros((*small[1].shape, 3), dtype=np.uint8)
        for code in range(1, len(class_names)):
            first_rgb[small[0] == code] = CLASS_RGB[code][:3]
            second_rgb[small[1] == code] = CLASS_RGB[code][:3]
        agreement_rgb = np.zeros((*small[2].shape, 3), dtype=np.uint8)
        agreement_rgb[small[2] == 0] = (50, 50, 50)
        agreement_rgb[small[2] == 1] = (40, 210, 90)
        agreement_rgb[small[2] == 2] = (255, 50, 40)
        figure, axes = plt.subplots(1, 3, figsize=(21, 7), constrained_layout=True)
        axes[0].imshow(first_rgb)
        axes[0].set_title(first_path.stem.replace("_prediction", ""))
        axes[1].imshow(second_rgb)
        axes[1].set_title(second_path.stem.replace("_prediction", ""))
        axes[2].imshow(agreement_rgb)
        axes[2].set_title("Gray: background agreement | Green: foreground agreement | Red: disagreement")
        for axis in axes:
            axis.axis("off")
        comparison_path = output_dir / "cross_sensor_comparison.png"
        figure.savefig(comparison_path, dpi=150)
        plt.close(figure)

    result = {
        "reference_prediction": str(first_path),
        "aligned_prediction": str(second_path),
        "common_valid_pixels": int(valid.sum()),
        "overall_exact_agreement": float(exact[valid].mean()),
        "union_foreground_pixels": int(union_foreground.sum()),
        "foreground_union_exact_class_agreement": float(exact[union_foreground].mean()),
        "confusion_matrix_rows_first_columns_second": confusion.tolist(),
        "per_class": per_class,
        "agreement_raster": str(agreement_path),
        "comparison_overview": str(comparison_path),
    }
    (output_dir / "cross_sensor_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def predict_boundary_raster(
    model: torch.nn.Module,
    image_path: Path,
    boundary: gpd.GeoDataFrame,
    output_dir: Path,
    config: dict,
    device: torch.device,
    amp_mode: str,
    patch_size: int,
    stride: int,
    batch_size: int,
    max_overview_dimension: int,
    checkpoint_label: str,
) -> dict:
    data_config = config["data"]
    bands = tuple(int(value) for value in data_config.get("bands", [1, 2, 3, 4]))
    mean, std = _normalization(data_config, len(bands))
    class_names = list(config["classes"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(image_path) as src:
        if src.count < max(bands):
            raise ValueError(f"{image_path.name} has {src.count} bands, requires {max(bands)}")
        boundary_local = boundary.to_crs(src.crs)
        crop = _integer_crop_window(src, tuple(boundary_local.total_bounds))
        transform = window_transform(crop, src.transform)
        image = src.read(indexes=bands, window=crop, masked=False)
        height, width = image.shape[1:]
        inside = rasterize(
            [(geometry, 1) for geometry in boundary_local.geometry if geometry is not None and not geometry.is_empty],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype="uint8",
            all_touched=False,
        ).astype(bool)
        image_valid = np.any(image != 0, axis=0)
        valid = inside & image_valid
        if not np.any(valid):
            raise ValueError(f"No valid image pixels inside boundary for {image_path.name}")

        rows = _positions(height, patch_size, stride)
        cols = _positions(width, patch_size, stride)
        coordinates = [
            (row, col, min(patch_size, height - row), min(patch_size, width - col))
            for row in rows
            for col in cols
            if np.any(valid[row : row + patch_size, col : col + patch_size])
        ]
        blend_1d = np.maximum(np.hanning(patch_size).astype(np.float32), 0.05)
        blend = blend_1d[:, None] * blend_1d[None, :]
        score_sum = np.zeros((len(class_names), height, width), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)

        for start in range(0, len(coordinates), batch_size):
            batch_coordinates = coordinates[start : start + batch_size]
            tiles = np.zeros((len(batch_coordinates), len(bands), patch_size, patch_size), dtype=np.float32)
            for index, (row, col, tile_height, tile_width) in enumerate(batch_coordinates):
                tile = image[:, row : row + tile_height, col : col + tile_width].astype(np.float32) / 255.0
                tiles[index, :, :tile_height, :tile_width] = (tile - mean) / std
            tensor = torch.from_numpy(tiles).to(device, non_blocking=True)
            with torch.no_grad(), autocast_context(device, amp_mode):
                logits = extract_logits(model(tensor)).float().cpu().numpy()
            for index, (row, col, tile_height, tile_width) in enumerate(batch_coordinates):
                tile_weight = blend[:tile_height, :tile_width]
                score_sum[:, row : row + tile_height, col : col + tile_width] += (
                    logits[index, :, :tile_height, :tile_width] * tile_weight[None]
                )
                weight_sum[row : row + tile_height, col : col + tile_width] += tile_weight

        prediction = score_sum.argmax(axis=0).astype(np.uint8)
        prediction[~valid] = 255
        stem = image_path.stem
        prediction_path = output_dir / f"{stem}_prediction.tif"
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype="uint8",
            transform=transform,
            nodata=255,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="ZSTD",
            predictor=2,
            BIGTIFF="IF_SAFER",
        )
        with rasterio.open(prediction_path, "w", **profile) as dst:
            dst.write(prediction, 1)
            dst.write_colormap(1, CLASS_RGB)
            dst.update_tags(
                checkpoint=checkpoint_label,
                classes=json.dumps({index: name for index, name in enumerate(class_names)}, ensure_ascii=False),
            )

    rgb = _stretch_rgb(image, valid)
    overview_path = output_dir / f"{image_path.stem}_overview.png"
    _write_overview(
        overview_path,
        rgb,
        prediction,
        valid,
        class_names,
        f"{image_path.name} | {checkpoint_label}",
        max_overview_dimension,
    )
    counts = {class_names[code]: int(np.count_nonzero(prediction == code)) for code in range(len(class_names))}
    valid_pixels = int(valid.sum())
    fractions = {name: count / valid_pixels for name, count in counts.items()}
    return {
        "image": str(image_path),
        "prediction": str(prediction_path),
        "overview": str(overview_path),
        "crop_shape": [height, width],
        "valid_pixels_inside_boundary": valid_pixels,
        "sliding_windows": len(coordinates),
        "class_pixels": counts,
        "class_fractions": fractions,
    }


def run_full_boundary_inference(
    checkpoint_path: str | Path,
    image_paths: list[str | Path],
    boundary_path: str | Path,
    output_dir: str | Path,
    patch_size: int = 512,
    stride: int = 384,
    batch_size: int = 8,
    max_overview_dimension: int = 2200,
    device_name: str = "auto",
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    device = _device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = copy.deepcopy(checkpoint["config"])
    config["model"]["pretrained_backbone"] = False
    model = build_model(config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    amp_mode = str(config.get("train", {}).get("amp", "bf16" if device.type == "cuda" else "none")).lower()
    if amp_mode == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp_mode = "fp16"
    if device.type == "cpu":
        amp_mode = "none"

    boundary = gpd.read_file(boundary_path)
    if boundary.empty or boundary.crs is None:
        raise ValueError("Boundary must contain geometry and a CRS")
    checkpoint_label = f"{checkpoint_path.parent.name} best epoch {int(checkpoint['epoch']) + 1}"
    results = []
    for image_path in image_paths:
        results.append(
            predict_boundary_raster(
                model=model,
                image_path=Path(image_path),
                boundary=boundary,
                output_dir=output_dir,
                config=config,
                device=device,
                amp_mode=amp_mode,
                patch_size=patch_size,
                stride=stride,
                batch_size=batch_size,
                max_overview_dimension=max_overview_dimension,
                checkpoint_label=checkpoint_label,
            )
        )
    comparison = compare_prediction_rasters(
        [Path(result["prediction"]) for result in results],
        output_dir,
        list(config["classes"]),
        max_overview_dimension,
    )
    summary = {
        "checkpoint": str(checkpoint_path),
        "best_epoch": int(checkpoint["epoch"]) + 1,
        "device": str(device),
        "patch_size": patch_size,
        "stride": stride,
        "boundary": str(boundary_path),
        "note": "Manual pattern shapefiles were not used; outputs are visual predictions only.",
        "results": results,
        "cross_sensor_comparison": comparison,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
