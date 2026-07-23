#!/usr/bin/env python
"""Prepare multisensor protected-area segmentation training data.

The script keeps the original files untouched and produces:

* tiled, losslessly compressed GeoTIFF imagery for fast random windows;
* one aligned uint8 label GeoTIFF per scene;
* a reserve-level train/validation/test split table;
* a CSV manifest containing positive and background training windows;
* a small smoke-test crop and overlay for fast visual QA.

Label values
------------
0   protected-area background
1   agriculture
2   aquaculture
3   residential and other activity
4   tourism development
5   industrial development
6   transport development
7   energy development
8   mining development
255 ignore (outside reserves, excluded classes, uncertain boundaries)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from pyproj import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.features import rasterize
from rasterio.transform import rowcol, xy
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely import contains_xy
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union


LOGGER = logging.getLogger("sample_utils")

CLASS_MAP = {
    "农业开发": 1,
    "养殖开发": 2,
    "居民点与其他活动": 3,
    "旅游开发": 4,
    "工业开发": 5,
    "交通开发": 6,
    "能源开发": 7,
    "矿产资源开发": 8,
}
EXCLUDED_TYPES = {"消失"}
CLASS_NAMES = {
    0: "background",
    1: "agriculture",
    2: "aquaculture",
    3: "residential_and_other",
    4: "tourism",
    5: "industrial",
    6: "transport",
    7: "energy",
    8: "mining",
    255: "ignore",
}
CLASS_COLORS = {
    1: (255, 214, 10),
    2: (0, 180, 255),
    3: (255, 72, 72),
    4: (255, 140, 0),
    5: (165, 42, 42),
    6: (185, 80, 255),
    7: (255, 0, 180),
    8: (120, 90, 60),
}
DEVELOPMENT_CLASS_CODES = tuple(range(1, 9))
WIDE_CLASS_CODES = (1, 2, 3, 4, 5, 7, 8)
TRANSPORT_CLASS_CODE = 6
CLASS_COLUMNS = [CLASS_NAMES[code] for code in DEVELOPMENT_CLASS_CODES]
SCENE_RE = re.compile(r"L1A(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class SceneInfo:
    scene_id: str
    path: Path
    width: int
    height: int
    count: int
    dtype: str
    crs: object
    transform: object
    bounds: object
    res_x: float
    res_y: float


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


def scene_id_from_text(value: object) -> str | None:
    text = str(value).strip()
    if re.fullmatch(r"\d{9,12}", text):
        return text
    match = SCENE_RE.search(text)
    return match.group(1) if match else None


def discover_shapefile(explicit: str | None, folder: Path, label: str) -> Path:
    if explicit:
        path = Path(explicit)
    else:
        matches = sorted(folder.glob("*.shp"))
        if len(matches) != 1:
            raise ValueError(f"Expected one {label} shapefile in {folder}, found {len(matches)}")
        path = matches[0]
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def polygonal_only(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        parts = [part for part in geom.geoms if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty]
        return unary_union(parts) if parts else None
    return None


def clean_geometry(frame: gpd.GeoDataFrame, label: str) -> gpd.GeoDataFrame:
    frame = frame.copy()
    invalid = ~frame.geometry.is_valid
    if invalid.any():
        LOGGER.warning("%s contains %d invalid geometries; applying make_valid", label, int(invalid.sum()))
        frame.loc[invalid, "geometry"] = frame.loc[invalid, "geometry"].make_valid()
    frame["geometry"] = frame.geometry.map(polygonal_only)
    before = len(frame)
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    if len(frame) != before:
        LOGGER.warning("Dropped %d empty/non-polygon %s geometries", before - len(frame), label)
    return frame


def read_vectors(
    pattern_path: Path,
    bound_path: Path,
    type_field: str,
    scene_field: str,
    reserve_name_field: str,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    patterns = gpd.read_file(pattern_path, encoding="UTF-8")
    reserves = gpd.read_file(bound_path, encoding="UTF-8")
    for field, frame, label in (
        (type_field, patterns, "pattern"),
        (scene_field, patterns, "pattern"),
        (reserve_name_field, reserves, "reserve"),
    ):
        if field not in frame.columns:
            raise KeyError(f"Missing {label} field {field!r}; available: {list(frame.columns)}")
    if patterns.crs is None or reserves.crs is None:
        raise ValueError("Both shapefiles must have a CRS")
    if patterns.crs != reserves.crs:
        reserves = reserves.to_crs(patterns.crs)

    patterns = clean_geometry(patterns, "pattern")
    reserves = clean_geometry(reserves, "reserve")
    patterns = patterns.reset_index(drop=True)
    reserves = reserves.reset_index(drop=True)
    patterns["feature_id"] = [f"F{i + 1:06d}" for i in range(len(patterns))]
    patterns["scene_id"] = patterns[scene_field].map(scene_id_from_text)
    patterns["class_code"] = patterns[type_field].map(CLASS_MAP)
    patterns["label_status"] = np.where(
        patterns[type_field].isin(EXCLUDED_TYPES), "ignore", np.where(patterns["class_code"].notna(), "target", "unknown")
    )
    patterns["class_code"] = patterns["class_code"].fillna(255).astype("uint16")

    reserves["reserve_id"] = [f"PA{i + 1:04d}" for i in range(len(reserves))]
    reserves["reserve_name"] = reserves[reserve_name_field].fillna(reserves["reserve_id"]).astype(str)
    return patterns, reserves


def discover_scenes(image_dir: Path, selected: set[str] | None = None) -> dict[str, SceneInfo]:
    scenes: dict[str, SceneInfo] = {}
    for path in sorted(image_dir.glob("*.tif*")):
        if path.name.lower().endswith(".ovr"):
            continue
        scene_id = scene_id_from_text(path.name)
        if not scene_id or (selected and scene_id not in selected):
            continue
        if scene_id in scenes:
            raise ValueError(f"Duplicate TIFF for scene {scene_id}: {scenes[scene_id].path} and {path}")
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
        raise FileNotFoundError(f"No TIFF scenes found in {image_dir}")
    return scenes


def validate_inputs(patterns: gpd.GeoDataFrame, reserves: gpd.GeoDataFrame, scenes: dict[str, SceneInfo]) -> None:
    missing_scene = sorted(set(patterns["scene_id"].dropna()) - set(scenes))
    if missing_scene:
        raise ValueError(f"Pattern scenes without matching TIFF files: {missing_scene}")
    no_scene_id = int(patterns["scene_id"].isna().sum())
    if no_scene_id:
        raise ValueError(f"{no_scene_id} patterns have no L1A scene id")
    for scene in scenes.values():
        if scene.count != 4:
            raise ValueError(f"{scene.path.name} has {scene.count} bands; expected 4")
        scene_crs = CRS.from_user_input(scene.crs)
        pattern_crs = CRS.from_user_input(patterns.crs)
        equivalent = scene_crs.equals(pattern_crs, ignore_axis_order=True)
        if not equivalent and scene_crs.is_geographic and pattern_crs.is_geographic:
            # Some delivered GF2 files describe CGCS2000 with an unnamed datum
            # and spheroid instead of the EPSG:4490 authority code. Accept the
            # definition only when its ellipsoid and prime meridian agree to a
            # tight tolerance; this does not silently accept WGS84.
            equivalent = (
                math.isclose(
                    scene_crs.ellipsoid.semi_major_metre,
                    pattern_crs.ellipsoid.semi_major_metre,
                    rel_tol=0.0,
                    abs_tol=1e-4,
                )
                and math.isclose(
                    scene_crs.ellipsoid.inverse_flattening,
                    pattern_crs.ellipsoid.inverse_flattening,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                and math.isclose(
                    scene_crs.prime_meridian.longitude,
                    pattern_crs.prime_meridian.longitude,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            )
        if not equivalent:
            raise ValueError(f"CRS mismatch for {scene.path.name}: {scene.crs} versus {patterns.crs}")
    LOGGER.info("Validated %d patterns, %d reserves and %d scenes", len(patterns), len(reserves), len(scenes))


def assign_patterns_to_reserves(patterns: gpd.GeoDataFrame, reserves: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    points = gpd.GeoDataFrame(
        patterns[["feature_id"]].copy(), geometry=patterns.geometry.representative_point(), crs=patterns.crs
    )
    joined = gpd.sjoin(
        points,
        reserves[["reserve_id", "reserve_name", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined.sort_values(["feature_id", "reserve_id"], na_position="last").drop_duplicates("feature_id")
    lookup = joined.set_index("feature_id")[["reserve_id", "reserve_name"]]
    result = patterns.join(lookup, on="feature_id")

    missing = result["reserve_id"].isna()
    if missing.any():
        LOGGER.warning("%d pattern representative points were not inside a reserve; using maximum overlap", int(missing.sum()))
        reserve_sindex = reserves.sindex
        for idx in result.index[missing]:
            geom = result.at[idx, "geometry"]
            candidates = list(reserve_sindex.query(geom, predicate="intersects"))
            if not candidates:
                continue
            best = max(candidates, key=lambda i: geom.intersection(reserves.at[i, "geometry"]).area)
            result.at[idx, "reserve_id"] = reserves.at[best, "reserve_id"]
            result.at[idx, "reserve_name"] = reserves.at[best, "reserve_name"]

    # A few hand-drawn polygons can sit just outside the official boundary because
    # of geometric correction error. Prefer an exact protected-area name match
    # instead of assigning those polygons to an arbitrary nearest reserve.
    missing = result["reserve_id"].isna()
    if missing.any():
        name_lookup = (
            reserves.drop_duplicates("reserve_name")
            .set_index("reserve_name")[["reserve_id"]]
            .to_dict()["reserve_id"]
        )
        for idx in result.index[missing]:
            candidate_names = []
            for field in ("PA_STD", "ZRBHDMC"):
                if field in result.columns and pd.notna(result.at[idx, field]):
                    candidate_names.append(str(result.at[idx, field]))
            for name in candidate_names:
                reserve_id = name_lookup.get(name)
                if reserve_id:
                    result.at[idx, "reserve_id"] = reserve_id
                    result.at[idx, "reserve_name"] = name
                    break
    missing = result["reserve_id"].isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} patterns could not be assigned to a protected area")
    return result


def scene_subsets(
    scene: SceneInfo,
    patterns: gpd.GeoDataFrame,
    reserves: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    scene_box = box(*scene.bounds)
    pattern_sub = patterns[patterns["scene_id"] == scene.scene_id].copy()
    reserve_hits = list(reserves.sindex.query(scene_box, predicate="intersects"))
    reserve_sub = reserves.iloc[reserve_hits].copy()
    # Only use protected areas explicitly represented by this scene's labelled
    # polygons. A scene may graze unrelated reserves for which annotation
    # completeness is unknown; treating those as clean background is unsafe.
    represented = set(pattern_sub["reserve_id"].dropna())
    reserve_sub = reserve_sub[reserve_sub["reserve_id"].isin(represented)].copy()
    return pattern_sub, reserve_sub


def union_geometries(geometries: Iterable) -> object | None:
    clean = [geom for geom in geometries if geom is not None and not geom.is_empty]
    return unary_union(clean) if clean else None


def rasterize_labels(
    out_shape: tuple[int, int],
    transform,
    reserve_sub: gpd.GeoDataFrame,
    pattern_sub: gpd.GeoDataFrame,
    ignore_boundary_px: int,
) -> np.ndarray:
    height, width = out_shape
    roi = rasterize(
        ((geom, 1) for geom in reserve_sub.geometry if geom is not None and not geom.is_empty),
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[roi == 1] = 0

    dissolved: dict[int, object] = {}
    for code in DEVELOPMENT_CLASS_CODES:
        geom = union_geometries(pattern_sub.loc[pattern_sub["class_code"] == code, "geometry"])
        if geom is not None and not geom.is_empty:
            dissolved[code] = geom
            rasterize(
                [(geom, code)],
                out=mask,
                transform=transform,
                all_touched=False,
            )

    ignored_geom = union_geometries(pattern_sub.loc[pattern_sub["class_code"] == 255, "geometry"])
    if ignored_geom is not None and not ignored_geom.is_empty:
        rasterize([(ignored_geom, 255)], out=mask, transform=transform, all_touched=False)

    if ignore_boundary_px > 0:
        pixel_size = max(abs(transform.a), abs(transform.e))
        buffer_distance = ignore_boundary_px * pixel_size
        boundary_geoms = []
        for geom in list(dissolved.values()) + ([ignored_geom] if ignored_geom is not None else []):
            if geom is not None and not geom.is_empty:
                boundary_geoms.append(geom.boundary.buffer(buffer_distance))
        boundary_union = union_geometries(boundary_geoms)
        if boundary_union is not None and not boundary_union.is_empty:
            rasterize([(boundary_union, 255)], out=mask, transform=transform, all_touched=False)

    mask[roi == 0] = 255
    return mask


def gtiff_profile(
    width: int,
    height: int,
    count: int,
    dtype: str,
    crs,
    transform,
    block_size: int,
    compression: str,
    nodata: int | None = None,
) -> dict:
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": count,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "tiled": True,
        "blockxsize": block_size,
        "blockysize": block_size,
        "BIGTIFF": "YES",
        "NUM_THREADS": "ALL_CPUS",
    }
    if compression.upper() != "NONE":
        profile["compress"] = compression.lower()
    if dtype in {"uint8", "uint16", "int16"}:
        profile["predictor"] = 2
    if nodata is not None:
        profile["nodata"] = nodata
    return profile


def write_tiled_image(
    scene: SceneInfo,
    output_path: Path,
    block_size: int,
    compression: str,
    copy_strip_rows: int,
    build_overviews: bool,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        LOGGER.info("Image exists, skipping: %s", output_path)
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".partial")
    if tmp.exists():
        tmp.unlink()
    LOGGER.info("Tiling image %s -> %s", scene.path.name, output_path.name)
    with rasterio.Env(GDAL_CACHEMAX=4096):
        with rasterio.open(scene.path) as src:
            profile = gtiff_profile(
                src.width, src.height, src.count, src.dtypes[0], src.crs, src.transform, block_size, compression
            )
            with rasterio.open(tmp, "w", **profile) as dst:
                if src.count == 4:
                    dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined)
                dst.update_tags(
                    source_file=src.name,
                    band_order="red,green,blue,nir",
                    note="Band 4 is confirmed NIR and intentionally stored as data, not alpha",
                )
                for row_off in range(0, src.height, copy_strip_rows):
                    rows = min(copy_strip_rows, src.height - row_off)
                    win = Window(0, row_off, src.width, rows)
                    dst.write(src.read(window=win, masked=False), window=win)
                    if row_off == 0 or row_off + rows == src.height or row_off % (copy_strip_rows * 20) == 0:
                        LOGGER.info("  %s: %.1f%%", scene.scene_id, 100.0 * (row_off + rows) / src.height)
                if build_overviews:
                    dst.build_overviews([2, 4, 8, 16], Resampling.average)
                    dst.update_tags(ns="rio_overview", resampling="average")
    tmp.replace(output_path)


def write_label_raster(
    scene: SceneInfo,
    reserve_sub: gpd.GeoDataFrame,
    pattern_sub: gpd.GeoDataFrame,
    output_path: Path,
    block_size: int,
    compression: str,
    ignore_boundary_px: int,
    label_strip_rows: int,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        LOGGER.info("Label exists, skipping: %s", output_path)
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".partial")
    if tmp.exists():
        tmp.unlink()
    LOGGER.info("Rasterizing label for scene %s (%d patterns, %d reserves)", scene.scene_id, len(pattern_sub), len(reserve_sub))
    with rasterio.Env(GDAL_CACHEMAX=8192):
        profile = gtiff_profile(
            scene.width,
            scene.height,
            1,
            "uint8",
            scene.crs,
            scene.transform,
            block_size,
            compression,
            nodata=255,
        )
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.colorinterp = (ColorInterp.gray,)
            dst.update_tags(classes=json.dumps(CLASS_NAMES, ensure_ascii=False), ignore_index=255)
            stripe = max(block_size, label_strip_rows)
            reserve_sindex = reserve_sub.sindex
            pattern_sindex = pattern_sub.sindex
            summary_counts = np.zeros(256, dtype=np.int64)
            for row_off in range(0, scene.height, stripe):
                rows = min(stripe, scene.height - row_off)
                win = Window(0, row_off, scene.width, rows)
                transform = window_transform(win, scene.transform)
                stripe_box = box(*window_bounds(win, scene.transform))
                expand = ignore_boundary_px * max(scene.res_x, scene.res_y)
                query_box = stripe_box.buffer(expand) if expand > 0 else stripe_box
                reserve_hits = list(reserve_sindex.query(query_box, predicate="intersects"))
                pattern_hits = list(pattern_sindex.query(query_box, predicate="intersects"))
                reserve_stripe = reserve_sub.iloc[reserve_hits]
                pattern_stripe = pattern_sub.iloc[pattern_hits]
                mask = rasterize_labels(
                    (rows, scene.width), transform, reserve_stripe, pattern_stripe, ignore_boundary_px
                )
                dst.write(mask, 1, window=win)
                summary_counts += np.bincount(mask.ravel(), minlength=256)
                del mask
                if row_off == 0 or row_off + rows == scene.height or row_off % (stripe * 5) == 0:
                    LOGGER.info("  %s label: %.1f%%", scene.scene_id, 100.0 * (row_off + rows) / scene.height)
        summary = {int(v): int(summary_counts[v]) for v in np.flatnonzero(summary_counts)}
        LOGGER.info("  label pixels: %s", summary)
    tmp.replace(output_path)


def clip_window(center_row: float, center_col: float, size: int, height: int, width: int) -> Window:
    if size > height or size > width:
        raise ValueError(f"Window {size} is larger than raster {width}x{height}")
    row_off = int(round(center_row - size / 2))
    col_off = int(round(center_col - size / 2))
    row_off = min(max(row_off, 0), height - size)
    col_off = min(max(col_off, 0), width - size)
    return Window(col_off, row_off, size, size)


def write_smoke_test(
    scene: SceneInfo,
    patterns: gpd.GeoDataFrame,
    reserves: gpd.GeoDataFrame,
    output_dir: Path,
    size: int,
    block_size: int,
    compression: str,
    ignore_boundary_px: int,
) -> None:
    pattern_sub, reserve_sub = scene_subsets(scene, patterns, reserves)
    target = pattern_sub[pattern_sub["class_code"].isin(DEVELOPMENT_CLASS_CODES)]
    if target.empty:
        raise ValueError(f"Scene {scene.scene_id} has no target patterns")
    preferred = target[target["class_code"] == 2]
    feature = (preferred if not preferred.empty else target).iloc[0]
    point = feature.geometry.representative_point()
    center_row, center_col = rowcol(scene.transform, point.x, point.y)
    win = clip_window(center_row, center_col, size, scene.height, scene.width)
    win_transform = window_transform(win, scene.transform)
    win_box = box(*window_bounds(win, scene.transform))
    reserve_crop = reserve_sub.iloc[list(reserve_sub.sindex.query(win_box, predicate="intersects"))].copy()
    pattern_crop = pattern_sub.iloc[list(pattern_sub.sindex.query(win_box, predicate="intersects"))].copy()
    mask = rasterize_labels((size, size), win_transform, reserve_crop, pattern_crop, ignore_boundary_px)

    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / f"scene_{scene.scene_id}_image.tif"
    label_path = output_dir / f"scene_{scene.scene_id}_label.tif"
    overlay_path = output_dir / f"scene_{scene.scene_id}_overlay.png"
    small_block = min(block_size, size)
    small_block = max(16, (small_block // 16) * 16)
    with rasterio.open(scene.path) as src:
        image = src.read(window=win, masked=False)
        profile = gtiff_profile(
            size, size, src.count, src.dtypes[0], src.crs, win_transform, small_block, compression
        )
        with rasterio.open(image_path, "w", **profile) as dst:
            dst.write(image)
            dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined)
            dst.update_tags(band_order="red,green,blue,nir")
    label_profile = gtiff_profile(size, size, 1, "uint8", scene.crs, win_transform, small_block, compression, 255)
    with rasterio.open(label_path, "w", **label_profile) as dst:
        dst.write(mask, 1)
        dst.colorinterp = (ColorInterp.gray,)

    rgb = np.moveaxis(image[:3], 0, -1).astype(np.float32)
    for band in range(3):
        lo, hi = np.percentile(rgb[..., band], [1, 99])
        rgb[..., band] = np.clip((rgb[..., band] - lo) * 255.0 / max(hi - lo, 1.0), 0, 255)
    overlay = rgb.astype(np.uint8)
    for code, color in CLASS_COLORS.items():
        selected = mask == code
        if selected.any():
            overlay[selected] = (0.45 * overlay[selected] + 0.55 * np.asarray(color)).astype(np.uint8)
    Image.fromarray(overlay, mode="RGB").save(overlay_path)
    values, counts = np.unique(mask, return_counts=True)
    summary = {CLASS_NAMES[int(v)]: int(c) for v, c in zip(values, counts)}
    LOGGER.info("Smoke test written to %s", output_dir)
    LOGGER.info("Smoke label summary: %s", summary)


def stable_unit_interval(text: str) -> float:
    value = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:15], 16)
    return value / float(16**15 - 1)


def split_score(
    assignment: dict[str, str],
    stats: pd.DataFrame,
    ratios: dict[str, float],
    class_columns: Sequence[str],
) -> float:
    total = stats[list(class_columns)].sum(axis=0).astype(float)
    score = 0.0
    for split, ratio in ratios.items():
        ids = [rid for rid, value in assignment.items() if value == split]
        actual = stats.loc[stats.index.intersection(ids), list(class_columns)].sum(axis=0).astype(float)
        desired = total * ratio
        score += float((((actual - desired) / (desired + 1.0)) ** 2).sum())
        desired_groups = len(stats) * ratio
        score += 0.15 * ((len(ids) - desired_groups) / max(desired_groups, 1.0)) ** 2
    return score


def automatic_reserve_splits(
    patterns: gpd.GeoDataFrame,
    reserves: gpd.GeoDataFrame,
    seed: int,
    split_ratios: tuple[float, float, float],
) -> pd.DataFrame:
    split_names = ("train", "val", "test")
    ratios = dict(zip(split_names, split_ratios))
    target = patterns[patterns["class_code"].isin(DEVELOPMENT_CLASS_CODES)]
    pivot = (
        target.pivot_table(index="reserve_id", columns="class_code", values="feature_id", aggfunc="count", fill_value=0)
        .rename(columns={code: CLASS_NAMES[code] for code in DEVELOPMENT_CLASS_CODES})
        .reindex(columns=CLASS_COLUMNS, fill_value=0)
    )
    base = reserves[["reserve_id", "reserve_name"]].drop_duplicates().set_index("reserve_id")
    stats = base.join(pivot, how="left").fillna(0)
    class_columns = CLASS_COLUMNS
    positive_stats = stats[stats[class_columns].sum(axis=1) > 0].copy()

    rng = random.Random(seed)
    best_assignment: dict[str, str] | None = None
    best_score = float("inf")
    group_ids = list(positive_stats.index)
    matrix = positive_stats[class_columns].to_numpy(dtype=np.float64)
    totals = matrix.sum(axis=0)
    ratio_array = np.asarray(split_ratios, dtype=np.float64)
    desired = ratio_array[:, None] * totals[None, :]
    desired_groups = ratio_array * len(group_ids)
    importance = np.max(matrix / (totals[None, :] + 1.0), axis=1)
    for trial in range(200):
        order = sorted(range(len(group_ids)), key=lambda i: -(importance[i] + rng.random() * 0.02))
        current = np.zeros((3, len(class_columns)), dtype=np.float64)
        group_counts = np.zeros(3, dtype=np.float64)
        assignment_idx = np.full(len(group_ids), -1, dtype=np.int8)
        for group_idx in order:
            candidate_scores = []
            for split_idx in range(3):
                candidate = current.copy()
                candidate[split_idx] += matrix[group_idx]
                candidate_groups = group_counts.copy()
                candidate_groups[split_idx] += 1
                class_cost = np.sum(((candidate - desired) / (desired + 1.0)) ** 2)
                group_cost = 0.15 * np.sum(
                    ((candidate_groups - desired_groups) / np.maximum(desired_groups, 1.0)) ** 2
                )
                candidate_scores.append(float(class_cost + group_cost))
            chosen = int(np.argmin(candidate_scores))
            assignment_idx[group_idx] = chosen
            current[chosen] += matrix[group_idx]
            group_counts[chosen] += 1
        score = float(
            np.sum(((current - desired) / (desired + 1.0)) ** 2)
            + 0.15 * np.sum(((group_counts - desired_groups) / np.maximum(desired_groups, 1.0)) ** 2)
        )
        if score < best_score:
            best_score = score
            best_assignment = {
                group_ids[i]: split_names[int(assignment_idx[i])] for i in range(len(group_ids))
            }

    assert best_assignment is not None
    cumulative = np.cumsum(split_ratios)
    for rid in stats.index:
        if rid in best_assignment:
            continue
        value = stable_unit_interval(f"{seed}:{rid}")
        best_assignment[rid] = split_names[int(np.searchsorted(cumulative, value, side="right"))]

    stats["split"] = pd.Series(best_assignment)
    stats[class_columns] = stats[class_columns].astype(int)
    return stats.reset_index()


def load_or_create_splits(
    path: Path,
    patterns: gpd.GeoDataFrame,
    reserves: gpd.GeoDataFrame,
    seed: int,
    split_ratios: tuple[float, float, float],
    overwrite: bool,
) -> pd.DataFrame:
    if path.exists() and not overwrite:
        LOGGER.info("Reusing reserve split file: %s", path)
        splits = pd.read_csv(path, encoding="utf-8-sig", dtype={"reserve_id": str})
    else:
        splits = automatic_reserve_splits(patterns, reserves, seed, split_ratios)
        path.parent.mkdir(parents=True, exist_ok=True)
        splits.to_csv(path, index=False, encoding="utf-8-sig")
        LOGGER.info("Wrote reserve split file: %s", path)
    required = {"reserve_id", "split"}
    if not required.issubset(splits.columns):
        raise ValueError(f"Split file must contain {sorted(required)}")
    invalid = set(splits["split"]) - {"train", "val", "test"}
    if invalid:
        raise ValueError(f"Invalid split names in {path}: {sorted(invalid)}")
    return splits


def random_points_in_polygon(geom, count: int, rng: random.Random, max_batches: int = 12) -> list[Point]:
    if geom is None or geom.is_empty:
        raise ValueError("Cannot sample an empty geometry")
    if count <= 0:
        return []
    minx, miny, maxx, maxy = geom.bounds
    points: list[Point] = []
    # Vectorized point-in-polygon is much faster than testing one Shapely Point
    # at a time for complex protected-area and activity geometries.
    batch_size = max(64, count * 8)
    for _ in range(max_batches):
        xs = np.asarray([rng.uniform(minx, maxx) for _ in range(batch_size)])
        ys = np.asarray([rng.uniform(miny, maxy) for _ in range(batch_size)])
        inside = contains_xy(geom, xs, ys)
        for x, y in zip(xs[inside], ys[inside]):
            points.append(Point(float(x), float(y)))
            if len(points) == count:
                return points
    representative = geom.representative_point()
    points.extend(representative for _ in range(count - len(points)))
    return points


def random_point_in_polygon(geom, rng: random.Random) -> Point:
    return random_points_in_polygon(geom, 1, rng)[0]


def window_from_point(scene: SceneInfo, point: Point, size: int, jitter_px: float, rng: random.Random) -> Window:
    center_row, center_col = rowcol(scene.transform, point.x, point.y)
    center_row += rng.uniform(-jitter_px, jitter_px)
    center_col += rng.uniform(-jitter_px, jitter_px)
    return clip_window(center_row, center_col, size, scene.height, scene.width)


def approximate_valid_fraction(window_geom, reserve_geom, grid_size: int = 5) -> float:
    """Estimate reserve coverage without an expensive polygon intersection."""
    minx, miny, maxx, maxy = window_geom.bounds
    xs = np.linspace(minx, maxx, grid_size + 2, dtype=np.float64)[1:-1]
    ys = np.linspace(miny, maxy, grid_size + 2, dtype=np.float64)[1:-1]
    grid_x, grid_y = np.meshgrid(xs, ys)
    return float(np.mean(contains_xy(reserve_geom, grid_x.ravel(), grid_y.ravel())))


def background_grid_windows(
    scene: SceneInfo,
    usable_geom,
    patch_size: int,
    rng: random.Random,
) -> list[Window]:
    """Create coarse candidate windows with centers inside a reserve."""
    minx, miny, maxx, maxy = usable_geom.bounds
    top_row, left_col = rowcol(scene.transform, minx, maxy)
    bottom_row, right_col = rowcol(scene.transform, maxx, miny)
    half = patch_size // 2
    row_start = max(half, min(top_row, bottom_row))
    row_stop = min(scene.height - half, max(top_row, bottom_row) + 1)
    col_start = max(half, min(left_col, right_col))
    col_stop = min(scene.width - half, max(left_col, right_col) + 1)
    if row_stop <= row_start or col_stop <= col_start:
        point = usable_geom.representative_point()
        return [window_from_point(scene, point, patch_size, 0, rng)]
    rows = np.arange(row_start, row_stop, patch_size, dtype=np.int64)
    cols = np.arange(col_start, col_stop, patch_size, dtype=np.int64)
    if not len(rows) or not len(cols):
        point = usable_geom.representative_point()
        return [window_from_point(scene, point, patch_size, 0, rng)]
    grid_cols, grid_rows = np.meshgrid(cols, rows)
    xs, ys = xy(scene.transform, grid_rows.ravel(), grid_cols.ravel(), offset="center")
    xs = np.asarray(xs)
    ys = np.asarray(ys)
    inside = contains_xy(usable_geom, xs, ys)
    candidates = [
        clip_window(float(row), float(col), patch_size, scene.height, scene.width)
        for row, col in zip(grid_rows.ravel()[inside], grid_cols.ravel()[inside])
    ]
    rng.shuffle(candidates)
    return candidates


def create_manifest(
    scenes: dict[str, SceneInfo],
    patterns: gpd.GeoDataFrame,
    reserves: gpd.GeoDataFrame,
    splits: pd.DataFrame,
    path: Path,
    patch_size: int,
    max_windows_per_feature: int,
    positive_fill_target: float,
    jitter_fraction: float,
    negative_ratio: float,
    min_negatives_per_reserve: int,
    min_valid_fraction: float,
    seed: int,
) -> pd.DataFrame:
    rng = random.Random(seed)
    split_lookup = splits.set_index("reserve_id")["split"].to_dict()
    reserve_lookup = reserves.set_index("reserve_id")
    scene_pattern_frames = {
        sid: subset.reset_index(drop=True) for sid, subset in patterns.groupby("scene_id", sort=False)
    }
    rows: list[dict] = []
    targets = patterns[patterns["class_code"].isin(DEVELOPMENT_CLASS_CODES)].copy()
    targets = targets[targets["scene_id"].isin(scenes)]

    for feature in targets.itertuples():
        scene = scenes[feature.scene_id]
        pixel_area = max(scene.res_x * scene.res_y, 1e-20)
        area_pixels = max(feature.geometry.area / pixel_area, 1.0)
        windows = int(math.ceil(area_pixels / (patch_size * patch_size * positive_fill_target)))
        windows = min(max(windows, 1), max_windows_per_feature)
        points = [feature.geometry.representative_point()]
        points.extend(random_points_in_polygon(feature.geometry, windows - 1, rng))
        for point in points:
            win = window_from_point(scene, point, patch_size, patch_size * jitter_fraction, rng)
            rows.append(
                {
                    "scene_id": feature.scene_id,
                    "image_name": scene.path.name,
                    "reserve_id": feature.reserve_id,
                    "reserve_name": feature.reserve_name,
                    "split": split_lookup[feature.reserve_id],
                    "row_off": int(win.row_off),
                    "col_off": int(win.col_off),
                    "height": patch_size,
                    "width": patch_size,
                    "sample_source": "positive_anchor",
                    "anchor_feature_id": feature.feature_id,
                    "anchor_class": int(feature.class_code),
                }
            )

    positives = pd.DataFrame(rows)
    LOGGER.info("Generated %d positive-anchor windows", len(positives))
    positive_counts = positives.groupby(["scene_id", "reserve_id"]).size().to_dict() if not positives.empty else {}

    for scene_id, scene in scenes.items():
        scene_box = box(*scene.bounds)
        scene_patterns = scene_pattern_frames.get(scene_id)
        pattern_sindex = scene_patterns.sindex if scene_patterns is not None and not scene_patterns.empty else None
        represented = set(scene_patterns["reserve_id"].dropna()) if scene_patterns is not None else set()
        reserve_indices = [
            idx
            for idx in reserves.sindex.query(scene_box, predicate="intersects")
            if reserves.iloc[idx]["reserve_id"] in represented
        ]
        for reserve_idx in reserve_indices:
            reserve = reserves.iloc[reserve_idx]
            usable_geom = reserve.geometry.intersection(scene_box)
            if usable_geom.is_empty:
                continue
            n_positive = positive_counts.get((scene_id, reserve.reserve_id), 0)
            n_negative = max(min_negatives_per_reserve, int(math.ceil(n_positive * negative_ratio)))
            accepted = 0
            candidate_windows = background_grid_windows(scene, usable_geom, patch_size, rng)
            for win in candidate_windows:
                if accepted >= n_negative:
                    break
                win_geom = box(*window_bounds(win, scene.transform))
                valid_fraction = approximate_valid_fraction(win_geom, reserve.geometry)
                if valid_fraction < min_valid_fraction:
                    continue
                if pattern_sindex is not None:
                    # Bounding-box rejection is deliberately conservative and
                    # avoids thousands of expensive exact polygon intersections.
                    hits = list(pattern_sindex.query(win_geom))
                    if hits:
                        continue
                rows.append(
                    {
                        "scene_id": scene_id,
                        "image_name": scene.path.name,
                        "reserve_id": reserve.reserve_id,
                        "reserve_name": reserve.reserve_name,
                        "split": split_lookup[reserve.reserve_id],
                        "row_off": int(win.row_off),
                        "col_off": int(win.col_off),
                        "height": patch_size,
                        "width": patch_size,
                        "sample_source": "background",
                        "anchor_feature_id": "",
                        "anchor_class": 0,
                    }
                )
                accepted += 1
            if accepted < n_negative:
                LOGGER.warning(
                    "Only found %d/%d pure background windows for scene %s reserve %s",
                    accepted,
                    n_negative,
                    scene_id,
                    reserve.reserve_id,
                )

    manifest = pd.DataFrame(rows)
    manifest = manifest.drop_duplicates(
        subset=["scene_id", "reserve_id", "row_off", "col_off", "sample_source", "anchor_class"]
    ).reset_index(drop=True)
    manifest.insert(0, "sample_id", [f"S{i + 1:07d}" for i in range(len(manifest))])
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False, encoding="utf-8-sig")
    LOGGER.info("Wrote %d sample windows to %s", len(manifest), path)
    LOGGER.info("Manifest summary:\n%s", manifest.groupby(["split", "sample_source", "anchor_class"]).size().to_string())
    return manifest


def write_metadata(output_dir: Path, args: argparse.Namespace, scenes: dict[str, SceneInfo]) -> None:
    metadata = {
        "class_names": CLASS_NAMES,
        "class_map_from_TYPE24": CLASS_MAP,
        "excluded_TYPE24": sorted(EXCLUDED_TYPES),
        "ignore_index": 255,
        "scene_ids": sorted(scenes),
        "settings": {
            "patch_size": args.patch_size,
            "ignore_boundary_px": args.ignore_boundary_px,
            "block_size": args.block_size,
            "label_strip_rows": args.label_strip_rows,
            "compression": args.compression,
            "seed": args.seed,
            "split_ratios": args.split_ratios,
        },
        "band_note": "Source metadata marks band 4 as alpha incorrectly; band 4 is confirmed NIR and is preserved as a fourth data band.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=("inspect", "smoke", "prepare", "manifest"), default="smoke")
    parser.add_argument("--image-dir", default="data/dataset/images")
    parser.add_argument("--pattern-shp", default=None)
    parser.add_argument("--bound-shp", default=None)
    parser.add_argument("--output-dir", default="data/dataset")
    parser.add_argument("--type-field", default="TYPE24")
    parser.add_argument("--scene-field", default="GF6_MAIN")
    parser.add_argument("--reserve-name-field", default="ZRBHDMC")
    parser.add_argument("--scene-id", action="append", dest="scene_ids", help="Repeat to process selected L1A ids")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--compression", choices=("NONE", "ZSTD", "DEFLATE", "LZW"), default="ZSTD")
    parser.add_argument("--copy-strip-rows", type=int, default=256)
    parser.add_argument("--label-strip-rows", type=int, default=2048)
    parser.add_argument("--build-overviews", action="store_true")
    parser.add_argument("--ignore-boundary-px", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--smoke-size", type=int, default=1024)
    parser.add_argument("--max-windows-per-feature", type=int, default=16)
    parser.add_argument("--positive-fill-target", type=float, default=0.25)
    parser.add_argument("--jitter-fraction", type=float, default=0.15)
    parser.add_argument("--negative-ratio", type=float, default=0.5)
    parser.add_argument("--min-negatives-per-reserve", type=int, default=4)
    parser.add_argument("--min-valid-fraction", type=float, default=0.25)
    parser.add_argument("--split-ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-image-tiling", action="store_true")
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
    if args.patch_size < 16:
        parser.error("--patch-size must be at least 16")
    if not math.isclose(sum(args.split_ratios), 1.0, abs_tol=1e-6):
        parser.error("--split-ratios must sum to 1")

    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    pattern_path = discover_shapefile(args.pattern_shp, Path("data/raw/vector/pattern"), "pattern")
    bound_path = discover_shapefile(args.bound_shp, Path("data/raw/vector/bound"), "bound")
    selected = set(args.scene_ids) if args.scene_ids else None

    patterns, reserves = read_vectors(
        pattern_path, bound_path, args.type_field, args.scene_field, args.reserve_name_field
    )
    all_scenes = discover_scenes(image_dir)
    validate_inputs(patterns, reserves, all_scenes)
    if selected:
        missing_selected = selected - set(all_scenes)
        if missing_selected:
            raise ValueError(f"Requested scene ids were not found: {sorted(missing_selected)}")
        scenes = {scene_id: all_scenes[scene_id] for scene_id in sorted(selected)}
    else:
        scenes = all_scenes
    patterns = assign_patterns_to_reserves(patterns, reserves)
    write_metadata(output_dir, args, scenes)

    type_summary = patterns.groupby([args.type_field, "class_code", "label_status"]).size().sort_values(ascending=False)
    LOGGER.info("TYPE24 mapping summary:\n%s", type_summary.to_string())
    LOGGER.info("Scene pattern counts:\n%s", patterns[patterns.scene_id.isin(scenes)].groupby("scene_id").size().sort_values(ascending=False).to_string())
    if args.mode == "inspect":
        return 0

    if args.mode == "smoke":
        scene = max(scenes.values(), key=lambda item: int((patterns["scene_id"] == item.scene_id).sum()))
        if args.scene_ids:
            scene = scenes[args.scene_ids[0]]
        write_smoke_test(
            scene,
            patterns,
            reserves,
            output_dir / "smoke",
            args.smoke_size,
            args.block_size,
            args.compression,
            args.ignore_boundary_px,
        )
        return 0

    split_path = output_dir / "manifests" / "reserve_splits.csv"
    splits = load_or_create_splits(
        split_path, patterns, reserves, args.seed, tuple(args.split_ratios), args.overwrite
    )
    selected_patterns = patterns[patterns["scene_id"].isin(scenes)].copy()

    if not args.skip_manifest:
        create_manifest(
            scenes,
            selected_patterns,
            reserves,
            splits,
            output_dir / "manifests" / "samples.csv",
            args.patch_size,
            args.max_windows_per_feature,
            args.positive_fill_target,
            args.jitter_fraction,
            args.negative_ratio,
            args.min_negatives_per_reserve,
            args.min_valid_fraction,
            args.seed,
        )
    if args.mode == "manifest":
        return 0

    for scene in scenes.values():
        pattern_sub, reserve_sub = scene_subsets(scene, patterns, reserves)
        if not args.skip_labels:
            write_label_raster(
                scene,
                reserve_sub,
                pattern_sub,
                output_dir / "labels" / f"scene_{scene.scene_id}_label.tif",
                args.block_size,
                args.compression,
                args.ignore_boundary_px,
                args.label_strip_rows,
                args.overwrite,
            )
        if not args.skip_image_tiling:
            write_tiled_image(
                scene,
                output_dir / "images" / f"scene_{scene.scene_id}_image.tif",
                args.block_size,
                args.compression,
                args.copy_strip_rows,
                args.build_overviews,
                args.overwrite,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit("_sample_utils.py is an internal module; run rebuild_training_samples.py")
