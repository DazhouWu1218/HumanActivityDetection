#!/usr/bin/env python
"""Rebuild segmentation labels and manifests with explicit imagery validity.

This is the canonical sample builder. It reads tiled imagery and writes aligned
labels, validity masks, manifests, split tables, and QA previews.

Key differences from the original builder
-----------------------------------------
* pixels where all four source bands are zero are treated as invalid imagery;
* invalid imagery and pixels outside represented protected areas are 255;
* wide activity classes use a small symmetric uncertainty boundary;
* transport polygons become a positive corridor plus an exterior ignore halo;
* train/val/test are separated by connected scene--reserve groups;
* candidate windows are checked against the actual image and final label.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import sys
from pathlib import Path
from typing import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.enums import ColorInterp
from rasterio.features import rasterize
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely.geometry import box

try:
    from scripts._sample_utils import (
        CLASS_COLORS,
        CLASS_COLUMNS,
        CLASS_MAP,
        CLASS_NAMES,
        DEVELOPMENT_CLASS_CODES,
        EXCLUDED_TYPES,
        TRANSPORT_CLASS_CODE,
        WIDE_CLASS_CODES,
        SceneInfo,
        assign_patterns_to_reserves,
        create_manifest,
        discover_scenes,
        discover_shapefile,
        gtiff_profile,
        read_vectors,
        scene_subsets,
        union_geometries,
        validate_inputs,
    )
except ModuleNotFoundError:  # Running as ``python scripts/rebuild_...py``.
    from _sample_utils import (  # type: ignore
        CLASS_COLORS,
        CLASS_COLUMNS,
        CLASS_MAP,
        CLASS_NAMES,
        DEVELOPMENT_CLASS_CODES,
        EXCLUDED_TYPES,
        TRANSPORT_CLASS_CODE,
        WIDE_CLASS_CODES,
        SceneInfo,
        assign_patterns_to_reserves,
        create_manifest,
        discover_scenes,
        discover_shapefile,
        gtiff_profile,
        read_vectors,
        scene_subsets,
        union_geometries,
        validate_inputs,
    )


LOGGER = logging.getLogger("rebuild_training_samples")
REBUILT_SCENE_RE = re.compile(r"scene_(\d+)_image", re.IGNORECASE)


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def discover_reused_scenes(image_dir: Path) -> dict[str, SceneInfo]:
    """Discover both original L1A names and ``scene_<id>_image.tif`` names."""
    try:
        return discover_scenes(image_dir)
    except FileNotFoundError:
        pass
    scenes: dict[str, SceneInfo] = {}
    for path in sorted(image_dir.glob("*.tif*")):
        if path.name.lower().endswith(".ovr"):
            continue
        match = REBUILT_SCENE_RE.search(path.name)
        if not match:
            continue
        scene_id = match.group(1)
        with rasterio.open(path) as src:
            scenes[scene_id] = SceneInfo(
                scene_id=scene_id,
                path=path,
                width=src.width,
                height=src.height,
                count=src.count,
                dtype=src.dtypes[0],
                crs=src.crs,
                transform=src.transform,
                bounds=src.bounds,
                res_x=abs(src.transform.a),
                res_y=abs(src.transform.e),
            )
    if not scenes:
        raise FileNotFoundError(f"No reusable TIFF scenes found in {image_dir}")
    return scenes


def component_table(patterns: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return connected scene/reserve components and their class statistics."""
    targets = patterns[patterns["class_code"].isin(DEVELOPMENT_CLASS_CODES)].copy()
    links = targets[["scene_id", "reserve_id"]].drop_duplicates()
    dsu = DisjointSet()
    for row in links.itertuples(index=False):
        dsu.union(f"scene:{row.scene_id}", f"reserve:{row.reserve_id}")

    roots = sorted({dsu.find(value) for value in dsu.parent})
    root_to_group = {root: f"G{i + 1:03d}" for i, root in enumerate(roots)}
    link_rows = []
    for row in links.itertuples(index=False):
        group_id = root_to_group[dsu.find(f"scene:{row.scene_id}")]
        link_rows.append({"scene_id": str(row.scene_id), "reserve_id": row.reserve_id, "group_id": group_id})
    link_table = pd.DataFrame(link_rows)

    target_groups = targets.merge(link_table, on=["scene_id", "reserve_id"], how="left")
    pivot = (
        target_groups.pivot_table(
            index="group_id", columns="class_code", values="feature_id", aggfunc="count", fill_value=0
        )
        .rename(columns={code: CLASS_NAMES[code] for code in DEVELOPMENT_CLASS_CODES})
        .reindex(columns=CLASS_COLUMNS, fill_value=0)
    )
    group_meta = link_table.groupby("group_id").agg(
        scene_count=("scene_id", "nunique"), reserve_count=("reserve_id", "nunique")
    )
    stats = group_meta.join(pivot, how="left").fillna(0)
    count_cols = ["scene_count", "reserve_count", *CLASS_COLUMNS]
    stats[count_cols] = stats[count_cols].astype(int)
    return link_table, stats.reset_index()


def assign_component_splits(
    link_table: pd.DataFrame,
    group_stats: pd.DataFrame,
    patterns: gpd.GeoDataFrame,
    reserves: gpd.GeoDataFrame,
    ratios: tuple[float, float, float],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign whole scene--reserve components to one split.

    The largest group is fixed to train.  Remaining groups are searched with a
    deterministic randomized greedy assignment, including a strong penalty if
    validation or test receives no example of a class that can be distributed.
    """
    split_names = ("train", "val", "test")
    class_cols = CLASS_COLUMNS
    stats = group_stats.set_index("group_id")
    matrix = stats[class_cols].to_numpy(dtype=np.float64)
    group_ids = list(stats.index)
    totals = matrix.sum(axis=0)
    desired = np.asarray(ratios)[:, None] * totals[None, :]
    desired_groups = np.asarray(ratios) * len(group_ids)
    largest = int(np.argmax(matrix.sum(axis=1)))
    rng = random.Random(seed)
    best: np.ndarray | None = None
    best_score = float("inf")

    for _ in range(3000):
        assignment = np.full(len(group_ids), -1, dtype=np.int8)
        assignment[largest] = 0
        order = [i for i in range(len(group_ids)) if i != largest]
        rng.shuffle(order)
        order.sort(key=lambda i: -(matrix[i].sum() * (0.75 + 0.5 * rng.random())))
        current = np.zeros((3, len(class_cols)), dtype=np.float64)
        current[0] = matrix[largest]
        group_counts = np.asarray([1.0, 0.0, 0.0])
        for group_idx in order:
            costs = []
            for split_idx in range(3):
                candidate = current.copy()
                candidate[split_idx] += matrix[group_idx]
                candidate_groups = group_counts.copy()
                candidate_groups[split_idx] += 1
                class_cost = np.sum(((candidate - desired) / (desired + 1.0)) ** 2)
                group_cost = 0.20 * np.sum(
                    ((candidate_groups - desired_groups) / np.maximum(desired_groups, 1.0)) ** 2
                )
                costs.append(float(class_cost + group_cost + rng.random() * 0.02))
            chosen = int(np.argmin(costs))
            assignment[group_idx] = chosen
            current[chosen] += matrix[group_idx]
            group_counts[chosen] += 1

        zero_penalty = 0.0
        distributable = (matrix > 0).sum(axis=0) >= 3
        for split_idx in (1, 2):
            zero_penalty += 25.0 * float(np.sum((current[split_idx] == 0) & distributable))
        score = float(
            np.sum(((current - desired) / (desired + 1.0)) ** 2)
            + 0.20 * np.sum(((group_counts - desired_groups) / np.maximum(desired_groups, 1.0)) ** 2)
            + zero_penalty
        )
        if score < best_score:
            best_score, best = score, assignment.copy()

    assert best is not None
    group_split = group_stats.copy()
    group_split["split"] = [split_names[int(best[group_ids.index(gid)])] for gid in group_split["group_id"]]
    reserve_links = link_table[["reserve_id", "group_id"]].drop_duplicates()
    if reserve_links["reserve_id"].duplicated().any():
        raise RuntimeError("A reserve was assigned to more than one connected component")
    base = reserves[["reserve_id", "reserve_name"]].drop_duplicates()
    reserve_splits = base.merge(reserve_links, on="reserve_id", how="left").merge(
        group_split[["group_id", "split"]], on="group_id", how="left"
    )
    # Unrepresented reserves never contribute samples, but retain deterministic metadata.
    reserve_splits["split"] = reserve_splits["split"].fillna("train")
    class_counts = (
        patterns[patterns["class_code"].isin(DEVELOPMENT_CLASS_CODES)]
        .pivot_table(index="reserve_id", columns="class_code", values="feature_id", aggfunc="count", fill_value=0)
        .rename(columns={code: CLASS_NAMES[code] for code in DEVELOPMENT_CLASS_CODES})
        .reindex(columns=class_cols, fill_value=0)
        .reset_index()
    )
    reserve_splits = reserve_splits.merge(class_counts, on="reserve_id", how="left").fillna(
        {column: 0 for column in class_cols}
    )
    reserve_splits[class_cols] = reserve_splits[class_cols].astype(int)
    return reserve_splits, group_split


def rasterize_rebuilt_labels(
    out_shape: tuple[int, int],
    transform,
    reserve_sub: gpd.GeoDataFrame,
    pattern_sub: gpd.GeoDataFrame,
    wide_boundary_px: float,
    transport_expand_px: float,
    transport_halo_px: float,
) -> np.ndarray:
    """Rasterize class-aware targets before applying the imagery valid mask."""
    roi = rasterize(
        ((geom, 1) for geom in reserve_sub.geometry if geom is not None and not geom.is_empty),
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    mask = np.full(out_shape, 255, dtype=np.uint8)
    mask[roi == 1] = 0
    pixel_size = max(abs(transform.a), abs(transform.e))

    wide_geometries: list[object] = []
    for code in WIDE_CLASS_CODES:
        geom = union_geometries(pattern_sub.loc[pattern_sub["class_code"] == code, "geometry"])
        if geom is None or geom.is_empty:
            continue
        rasterize([(geom, code)], out=mask, transform=transform, all_touched=False)
        wide_geometries.append(geom)

    if wide_boundary_px > 0 and wide_geometries:
        uncertainty = union_geometries(
            geom.boundary.buffer(wide_boundary_px * pixel_size) for geom in wide_geometries
        )
        if uncertainty is not None and not uncertainty.is_empty:
            boundary = rasterize(
                [(uncertainty, 1)], out_shape=out_shape, transform=transform, fill=0, dtype="uint8"
            )
            mask[boundary == 1] = 255

    transport = union_geometries(
        pattern_sub.loc[pattern_sub["class_code"] == TRANSPORT_CLASS_CODE, "geometry"]
    )
    if transport is not None and not transport.is_empty:
        corridor = transport.buffer(transport_expand_px * pixel_size) if transport_expand_px > 0 else transport
        if transport_halo_px > 0:
            halo_geom = corridor.buffer(transport_halo_px * pixel_size).difference(corridor)
            halo = rasterize([(halo_geom, 1)], out_shape=out_shape, transform=transform, fill=0, dtype="uint8")
            # Do not erase a confidently labelled wide-class polygon at a crossing.
            mask[(halo == 1) & (mask == 0)] = 255
        rasterize([(corridor, TRANSPORT_CLASS_CODE)], out=mask, transform=transform, all_touched=False)

    excluded = union_geometries(pattern_sub.loc[pattern_sub["class_code"] == 255, "geometry"])
    if excluded is not None and not excluded.is_empty:
        rasterize([(excluded, 255)], out=mask, transform=transform, all_touched=False)

    mask[roi == 0] = 255
    return mask


def write_scene_products(
    scene: SceneInfo,
    reserve_sub: gpd.GeoDataFrame,
    pattern_sub: gpd.GeoDataFrame,
    label_path: Path,
    valid_path: Path,
    block_size: int,
    compression: str,
    strip_rows: int,
    wide_boundary_px: float,
    transport_expand_px: float,
    transport_halo_px: float,
    overwrite: bool,
) -> dict[str, int]:
    if label_path.exists() and valid_path.exists() and not overwrite:
        LOGGER.info("Scene products exist, skipping %s", scene.scene_id)
        with rasterio.open(label_path) as src:
            counts = np.zeros(256, dtype=np.int64)
            for _, win in src.block_windows(1):
                values = src.read(1, window=win)
                counts += np.bincount(values.ravel(), minlength=256)
        return {str(i): int(counts[i]) for i in np.flatnonzero(counts)}

    label_path.parent.mkdir(parents=True, exist_ok=True)
    valid_path.parent.mkdir(parents=True, exist_ok=True)
    label_tmp = label_path.with_suffix(label_path.suffix + ".partial")
    valid_tmp = valid_path.with_suffix(valid_path.suffix + ".partial")
    for tmp in (label_tmp, valid_tmp):
        if tmp.exists():
            tmp.unlink()

    label_profile = gtiff_profile(
        scene.width, scene.height, 1, "uint8", scene.crs, scene.transform, block_size, compression, nodata=255
    )
    valid_profile = gtiff_profile(
        scene.width, scene.height, 1, "uint8", scene.crs, scene.transform, block_size, compression, nodata=0
    )
    stripe = max(block_size, strip_rows)
    reserve_sindex = reserve_sub.sindex
    pattern_sindex = pattern_sub.sindex
    expansion_px = max(wide_boundary_px, transport_expand_px + transport_halo_px)
    counts = np.zeros(256, dtype=np.int64)
    valid_pixels = 0
    total_pixels = scene.width * scene.height
    LOGGER.info("Building scene %s (%d patterns, %d reserves)", scene.scene_id, len(pattern_sub), len(reserve_sub))

    with rasterio.Env(GDAL_CACHEMAX=4096), rasterio.open(scene.path) as image_src:
        with rasterio.open(label_tmp, "w", **label_profile) as label_dst, rasterio.open(
            valid_tmp, "w", **valid_profile
        ) as valid_dst:
            label_dst.colorinterp = (ColorInterp.gray,)
            valid_dst.colorinterp = (ColorInterp.gray,)
            label_dst.update_tags(
                classes=json.dumps(CLASS_NAMES, ensure_ascii=False),
                ignore_index=255,
                black_rule="ignore where all 4 bands equal zero",
                wide_boundary_px=wide_boundary_px,
                transport_expand_px=transport_expand_px,
                transport_halo_px=transport_halo_px,
            )
            valid_dst.update_tags(valid_definition="1 where any of 4 bands is nonzero; 0 otherwise")
            for row_off in range(0, scene.height, stripe):
                rows = min(stripe, scene.height - row_off)
                win = Window(0, row_off, scene.width, rows)
                transform = window_transform(win, scene.transform)
                stripe_box = box(*window_bounds(win, scene.transform))
                query_box = stripe_box.buffer(expansion_px * max(scene.res_x, scene.res_y))
                reserve_hits = list(reserve_sindex.query(query_box, predicate="intersects"))
                pattern_hits = list(pattern_sindex.query(query_box, predicate="intersects"))
                mask = rasterize_rebuilt_labels(
                    (rows, scene.width),
                    transform,
                    reserve_sub.iloc[reserve_hits],
                    pattern_sub.iloc[pattern_hits],
                    wide_boundary_px,
                    transport_expand_px,
                    transport_halo_px,
                )
                image = image_src.read(window=win, masked=False)
                valid = np.any(image != 0, axis=0)
                mask[~valid] = 255
                label_dst.write(mask, 1, window=win)
                valid_dst.write(valid.astype(np.uint8), 1, window=win)
                counts += np.bincount(mask.ravel(), minlength=256)
                valid_pixels += int(valid.sum())
                if row_off == 0 or row_off + rows == scene.height or row_off % (stripe * 5) == 0:
                    LOGGER.info("  %s: %.1f%%", scene.scene_id, 100.0 * (row_off + rows) / scene.height)

    label_tmp.replace(label_path)
    valid_tmp.replace(valid_path)
    summary = {str(i): int(counts[i]) for i in np.flatnonzero(counts)}
    LOGGER.info(
        "  scene %s image-valid=%.3f labels=%s", scene.scene_id, valid_pixels / total_pixels, summary
    )
    return summary


def validate_candidates(
    candidates: pd.DataFrame,
    image_dir: Path,
    label_dir: Path,
    valid_dir: Path,
    output_path: Path,
    min_positive_image_valid: float,
    min_background_image_valid: float,
    min_positive_supervised: float,
    min_background_supervised: float,
    min_target_pixels: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    accepted_rows: list[dict] = []
    rejected_rows: list[dict] = []
    for scene_id, group in candidates.groupby("scene_id", sort=True):
        image_path = image_dir / f"scene_{scene_id}_image.tif"
        label_path = label_dir / f"scene_{scene_id}_label.tif"
        valid_path = valid_dir / f"scene_{scene_id}_valid.tif"
        with rasterio.open(image_path) as image_src, rasterio.open(label_path) as label_src, rasterio.open(
            valid_path
        ) as valid_src:
            for row in group.itertuples(index=False):
                win = Window(int(row.col_off), int(row.row_off), int(row.width), int(row.height))
                label = label_src.read(1, window=win, masked=False)
                valid = valid_src.read(1, window=win, masked=False) == 1
                pixel_count = label.size
                image_valid_fraction = float(valid.mean())
                supervised_fraction = float(np.mean(label != 255))
                foreground_pixels = int(np.isin(label, DEVELOPMENT_CLASS_CODES).sum())
                anchor_class = int(row.anchor_class)
                target_pixels = int(np.sum(label == anchor_class)) if anchor_class > 0 else 0
                record = row._asdict()
                record.update(
                    {
                        "image_valid_fraction": round(image_valid_fraction, 6),
                        "supervised_fraction": round(supervised_fraction, 6),
                        "foreground_pixels": foreground_pixels,
                        "target_pixels": target_pixels,
                        "ignore_pixels": int(np.sum(label == 255)),
                        "black_pixels": int(pixel_count - valid.sum()),
                    }
                )
                reasons = []
                if anchor_class > 0:
                    if image_valid_fraction < min_positive_image_valid:
                        reasons.append("low_image_valid")
                    if supervised_fraction < min_positive_supervised:
                        reasons.append("low_supervised")
                    if target_pixels < min_target_pixels:
                        reasons.append("too_few_anchor_pixels")
                else:
                    if image_valid_fraction < min_background_image_valid:
                        reasons.append("low_image_valid")
                    if supervised_fraction < min_background_supervised:
                        reasons.append("low_supervised")
                    if foreground_pixels:
                        reasons.append("foreground_in_background")
                if reasons:
                    record["rejection_reason"] = ";".join(reasons)
                    rejected_rows.append(record)
                else:
                    accepted_rows.append(record)

    accepted = pd.DataFrame(accepted_rows)
    rejected = pd.DataFrame(rejected_rows)
    if accepted.empty:
        raise RuntimeError("Every candidate window was rejected")
    accepted = accepted.drop(columns=["sample_id"], errors="ignore").reset_index(drop=True)
    accepted.insert(0, "sample_id", [f"R{i + 1:07d}" for i in range(len(accepted))])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    accepted.to_csv(output_path, index=False, encoding="utf-8-sig")
    rejected.to_csv(output_path.with_name("sample_rejections.csv"), index=False, encoding="utf-8-sig")
    LOGGER.info("Accepted %d/%d windows; rejected %d", len(accepted), len(candidates), len(rejected))
    LOGGER.info("Accepted summary:\n%s", accepted.groupby(["split", "anchor_class"]).size().to_string())
    if not rejected.empty:
        LOGGER.info("Rejection reasons:\n%s", rejected["rejection_reason"].value_counts().to_string())
    return accepted, rejected


def percentile_rgb(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rgb = np.moveaxis(image[:3], 0, -1).astype(np.float32)
    for band in range(3):
        values = rgb[..., band][valid]
        lo, hi = np.percentile(values, [1, 99]) if values.size else (0, 255)
        rgb[..., band] = np.clip((rgb[..., band] - lo) * 255.0 / max(float(hi - lo), 1.0), 0, 255)
    rgb[~valid] = 0
    return rgb.astype(np.uint8)


def write_audit_previews(
    manifest: pd.DataFrame,
    image_dir: Path,
    label_dir: Path,
    output_dir: Path,
    count: int,
    seed: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    positive = manifest[manifest["anchor_class"] > 0]
    if positive.empty:
        return
    sample = positive.sample(n=min(count, len(positive)), random_state=seed)
    for index, row in enumerate(sample.itertuples(index=False), 1):
        win = Window(int(row.col_off), int(row.row_off), int(row.width), int(row.height))
        with rasterio.open(image_dir / f"scene_{row.scene_id}_image.tif") as src:
            image = src.read(window=win, masked=False)
        with rasterio.open(label_dir / f"scene_{row.scene_id}_label.tif") as src:
            label = src.read(1, window=win, masked=False)
        valid = np.any(image != 0, axis=0)
        rgb = percentile_rgb(image, valid)
        overlay = rgb.copy()
        for code, color in CLASS_COLORS.items():
            selected = label == code
            overlay[selected] = (0.45 * overlay[selected] + 0.55 * np.asarray(color)).astype(np.uint8)
        ignore = (label == 255) & valid
        overlay[ignore] = (0.30 * overlay[ignore] + 0.70 * np.asarray([110, 110, 110])).astype(np.uint8)
        panel = np.concatenate([rgb, overlay], axis=1)
        Image.fromarray(panel, mode="RGB").save(
            output_dir / f"{index:02d}_{row.sample_id}_scene_{row.scene_id}_class_{row.anchor_class}.png"
        )


def write_metadata(output_dir: Path, args: argparse.Namespace, scenes: dict[str, SceneInfo]) -> None:
    metadata = {
        "version": "current",
        "classes": CLASS_NAMES,
        "class_map_from_TYPE24": CLASS_MAP,
        "excluded_TYPE24": sorted(EXCLUDED_TYPES),
        "ignore_index": 255,
        "imagery_validity": "valid if any of the four bands is nonzero; otherwise ignore",
        "label_policy": {
            "wide_boundary_px": args.wide_boundary_px,
            "transport_expand_px": args.transport_expand_px,
            "transport_halo_px": args.transport_halo_px,
        },
        "manifest_policy": {
            "patch_size": args.patch_size,
            "min_positive_image_valid": args.min_positive_image_valid,
            "min_background_image_valid": args.min_background_image_valid,
            "min_positive_supervised": args.min_positive_supervised,
            "min_background_supervised": args.min_background_supervised,
            "min_target_pixels": args.min_target_pixels,
        },
        "split_policy": "connected components of scene--reserve bipartite graph",
        "scene_ids": sorted(scenes),
        "image_storage": f"uses tiled imagery from {args.image_dir}",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=("inspect", "prepare", "manifest"), default="prepare")
    parser.add_argument("--image-dir", default="data/dataset/images")
    parser.add_argument("--pattern-shp", default=None)
    parser.add_argument("--bound-shp", default=None)
    parser.add_argument("--output-dir", default="data/dataset")
    parser.add_argument("--type-field", default="TYPE24")
    parser.add_argument("--scene-field", default="GF6_MAIN")
    parser.add_argument("--reserve-name-field", default="ZRBHDMC")
    parser.add_argument("--scene-id", action="append", dest="scene_ids")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--strip-rows", type=int, default=1024)
    parser.add_argument("--compression", choices=("ZSTD", "DEFLATE", "LZW"), default="ZSTD")
    parser.add_argument("--wide-boundary-px", type=float, default=2.0)
    parser.add_argument("--transport-expand-px", type=float, default=1.0)
    parser.add_argument("--transport-halo-px", type=float, default=2.0)
    parser.add_argument("--max-windows-per-feature", type=int, default=12)
    parser.add_argument("--positive-fill-target", type=float, default=0.25)
    parser.add_argument("--jitter-fraction", type=float, default=0.12)
    parser.add_argument("--negative-ratio", type=float, default=0.5)
    parser.add_argument("--min-negatives-per-reserve", type=int, default=4)
    parser.add_argument("--min-reserve-fraction", type=float, default=0.25)
    parser.add_argument("--min-positive-image-valid", type=float, default=0.80)
    parser.add_argument("--min-background-image-valid", type=float, default=0.95)
    parser.add_argument("--min-positive-supervised", type=float, default=0.15)
    parser.add_argument("--min-background-supervised", type=float, default=0.75)
    parser.add_argument("--min-target-pixels", type=int, default=32)
    parser.add_argument("--split-ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    parser.add_argument("--audit-previews", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-labels", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    if args.block_size < 16 or args.block_size % 16:
        parser.error("--block-size must be a multiple of 16")
    if args.patch_size < 16 or not math.isclose(sum(args.split_ratios), 1.0, abs_tol=1e-6):
        parser.error("invalid patch size or split ratios")

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    pattern_path = discover_shapefile(args.pattern_shp, Path("data/raw/vector/pattern"), "pattern")
    bound_path = discover_shapefile(args.bound_shp, Path("data/raw/vector/bound"), "bound")
    patterns, reserves = read_vectors(
        pattern_path, bound_path, args.type_field, args.scene_field, args.reserve_name_field
    )
    all_scenes = discover_reused_scenes(image_dir)
    validate_inputs(patterns, reserves, all_scenes)
    patterns = assign_patterns_to_reserves(patterns, reserves)
    selected = set(args.scene_ids or all_scenes.keys())
    missing = selected - set(all_scenes)
    if missing:
        raise ValueError(f"Unknown scene ids: {sorted(missing)}")
    scenes = {scene_id: all_scenes[scene_id] for scene_id in sorted(selected)}

    link_table, group_stats = component_table(patterns)
    reserve_splits, group_splits = assign_component_splits(
        link_table, group_stats, patterns, reserves, tuple(args.split_ratios), args.seed
    )
    manifest_dir = output_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    reserve_splits.to_csv(manifest_dir / "reserve_splits.csv", index=False, encoding="utf-8-sig")
    group_splits.to_csv(manifest_dir / "scene_reserve_groups.csv", index=False, encoding="utf-8-sig")
    link_table.merge(group_splits[["group_id", "split"]], on="group_id").to_csv(
        manifest_dir / "scene_reserve_links.csv", index=False, encoding="utf-8-sig"
    )
    write_metadata(output_dir, args, scenes)
    LOGGER.info(
        "Split group summary:\n%s",
        group_splits.groupby("split")[["scene_count", "reserve_count", *CLASS_COLUMNS]].sum().to_string(),
    )
    if args.mode == "inspect":
        return 0

    selected_patterns = patterns[patterns["scene_id"].isin(scenes)].copy()
    label_dir = output_dir / "labels"
    valid_dir = output_dir / "valid_masks"
    (output_dir / "audit").mkdir(parents=True, exist_ok=True)
    audit_rows = []
    if args.mode == "prepare" and not args.skip_labels:
        for scene in scenes.values():
            pattern_sub, reserve_sub = scene_subsets(scene, patterns, reserves)
            summary = write_scene_products(
                scene,
                reserve_sub,
                pattern_sub,
                label_dir / f"scene_{scene.scene_id}_label.tif",
                valid_dir / f"scene_{scene.scene_id}_valid.tif",
                args.block_size,
                args.compression,
                args.strip_rows,
                args.wide_boundary_px,
                args.transport_expand_px,
                args.transport_halo_px,
                args.overwrite,
            )
            audit_rows.append({"scene_id": scene.scene_id, **{f"pixels_{k}": v for k, v in summary.items()}})
        pd.DataFrame(audit_rows).fillna(0).to_csv(output_dir / "audit" / "scene_label_pixels.csv", index=False)

    if args.skip_manifest:
        return 0
    missing_products = [
        sid
        for sid in scenes
        if not (label_dir / f"scene_{sid}_label.tif").exists()
        or not (valid_dir / f"scene_{sid}_valid.tif").exists()
    ]
    if missing_products:
        raise FileNotFoundError(f"Labels/valid masks missing for scenes: {missing_products}")

    candidates = create_manifest(
        scenes,
        selected_patterns,
        reserves,
        reserve_splits,
        manifest_dir / "sample_candidates.csv",
        args.patch_size,
        args.max_windows_per_feature,
        args.positive_fill_target,
        args.jitter_fraction,
        args.negative_ratio,
        args.min_negatives_per_reserve,
        args.min_reserve_fraction,
        args.seed,
    )
    manifest, _ = validate_candidates(
        candidates,
        image_dir,
        label_dir,
        valid_dir,
        manifest_dir / "samples.csv",
        args.min_positive_image_valid,
        args.min_background_image_valid,
        args.min_positive_supervised,
        args.min_background_supervised,
        args.min_target_pixels,
    )
    # Hard assertions: a scene and a reserve must each occur in only one split.
    for column in ("scene_id", "reserve_id"):
        leakage = manifest.groupby(column)["split"].nunique()
        if (leakage > 1).any():
            raise RuntimeError(f"Split leakage detected for {column}: {leakage[leakage > 1].index.tolist()}")
    write_audit_previews(
        manifest,
        image_dir,
        label_dir,
        output_dir / "audit" / "sample_previews",
        args.audit_previews,
        args.seed,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        LOGGER.error("Interrupted; complete files are kept and .partial files are safe to remove")
        raise SystemExit(130)
