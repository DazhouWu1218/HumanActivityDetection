#!/usr/bin/env python
"""Consolidate GF1/GF2/GF6 imagery and polygons for dataset rebuilding.

Image-reference attributes in source shapefiles are intentionally ignored.
Each polygon is associated with every available image that spatially overlaps
it. Associations whose polygon footprint contains no non-black image pixels
are rejected, which prevents black image collars from becoming supervision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds
from rasterio.windows import Window, from_bounds as window_from_bounds
from shapely.geometry import box

try:
    from scripts._sample_utils import (
        CLASS_MAP,
        EXCLUDED_TYPES,
        SceneInfo,
        clean_geometry,
        scene_id_from_text,
        write_tiled_image,
    )
except ModuleNotFoundError:
    from _sample_utils import (  # type: ignore
        CLASS_MAP,
        EXCLUDED_TYPES,
        SceneInfo,
        clean_geometry,
        scene_id_from_text,
        write_tiled_image,
    )


LOGGER = logging.getLogger("prepare_multisensor_sources")
TARGET_CRS = "EPSG:4490"
IMAGE_SUFFIXES = {".tif", ".tiff"}


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def read_vector_auto(path: Path) -> tuple[gpd.GeoDataFrame, str]:
    failures: list[Exception] = []
    for encoding in ("UTF-8", "GB18030"):
        try:
            return gpd.read_file(path, encoding=encoding), encoding
        except UnicodeDecodeError as exc:
            failures.append(exc)
    raise failures[-1]


def sensor_from_name(path: Path) -> str:
    name = path.name.upper()
    for sensor in ("GF1", "GF2", "GF6"):
        if name.startswith(sensor):
            return sensor
    return "UNKNOWN"


def scene_from_path(path: Path) -> SceneInfo:
    scene_id = scene_id_from_text(path.name)
    if not scene_id:
        raise ValueError(f"No L1A scene id in {path}")
    with rasterio.open(path) as src:
        return SceneInfo(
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


def sampled_digest(path: Path, common_width: int, common_height: int) -> str:
    """Hash three small shared windows to audit duplicate scene deliveries."""
    digest = hashlib.sha256()
    size = min(128, common_width, common_height)
    offsets = (
        (0, 0),
        (max(0, (common_width - size) // 2), max(0, (common_height - size) // 2)),
        (max(0, common_width - size), max(0, common_height - size)),
    )
    with rasterio.open(path) as src:
        for col_off, row_off in offsets:
            data = src.read(window=Window(col_off, row_off, size, size), masked=False)
            digest.update(data.tobytes())
    return digest.hexdigest()


def discover_and_select_images(image_root: Path) -> tuple[dict[str, SceneInfo], pd.DataFrame, pd.DataFrame]:
    candidates: dict[str, list[SceneInfo]] = {}
    for path in sorted(image_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        scene = scene_from_path(path)
        if scene.count != 4 or scene.dtype != "uint8":
            raise ValueError(f"Expected 4-band uint8 imagery: {path} ({scene.count}, {scene.dtype})")
        candidates.setdefault(scene.scene_id, []).append(scene)

    selected: dict[str, SceneInfo] = {}
    selected_rows: list[dict] = []
    duplicate_rows: list[dict] = []
    for scene_id, options in sorted(candidates.items()):
        # Prefer the delivery containing the largest pixel footprint. Equal-size
        # files are resolved deterministically by modification time and path.
        chosen = max(
            options,
            key=lambda item: (
                item.width * item.height,
                item.path.stat().st_mtime_ns,
                str(item.path),
            ),
        )
        selected[scene_id] = chosen
        if len(options) > 1:
            common_width = min(item.width for item in options)
            common_height = min(item.height for item in options)
            digests = {str(item.path): sampled_digest(item.path, common_width, common_height) for item in options}
            pixels_match = len(set(digests.values())) == 1
            LOGGER.warning(
                "Duplicate scene %s: selected %s; sampled pixels match=%s",
                scene_id,
                chosen.path,
                pixels_match,
            )
            for item in options:
                duplicate_rows.append(
                    {
                        "scene_id": scene_id,
                        "path": str(item.path),
                        "selected": item.path == chosen.path,
                        "width": item.width,
                        "height": item.height,
                        "sample_digest": digests[str(item.path)],
                        "sampled_pixels_match": pixels_match,
                    }
                )
        selected_rows.append(
            {
                "scene_id": scene_id,
                "sensor": sensor_from_name(chosen.path),
                "source_path": str(chosen.path),
                "output_name": f"scene_{scene_id}_image.tif",
                "width": chosen.width,
                "height": chosen.height,
                "bands": chosen.count,
                "dtype": chosen.dtype,
                "crs": str(chosen.crs),
                "res_x": chosen.res_x,
                "res_y": chosen.res_y,
                "size_bytes": chosen.path.stat().st_size,
            }
        )
    if not selected:
        raise FileNotFoundError(f"No TIFF images found below {image_root}")
    return selected, pd.DataFrame(selected_rows), pd.DataFrame(duplicate_rows)


def scene_footprints(scenes: dict[str, SceneInfo]) -> gpd.GeoDataFrame:
    pieces = []
    for scene in scenes.values():
        frame = gpd.GeoDataFrame(
            {"scene_id": [scene.scene_id]}, geometry=[box(*scene.bounds)], crs=scene.crs
        ).to_crs(TARGET_CRS)
        pieces.append(frame)
    return gpd.GeoDataFrame(pd.concat(pieces, ignore_index=True), crs=TARGET_CRS)


def find_column(frame: gpd.GeoDataFrame, wanted: str) -> str | None:
    lookup = {str(column).upper(): str(column) for column in frame.columns}
    return lookup.get(wanted.upper())


def polygon_image_valid_fraction(
    source: rasterio.io.DatasetReader,
    geometry,
    max_side: int,
) -> tuple[float, int, int]:
    """Estimate non-black coverage inside a polygon without loading huge windows."""
    left, bottom, right, top = geometry.bounds
    raw = window_from_bounds(left, bottom, right, top, transform=source.transform)
    col0 = max(0, int(math.floor(raw.col_off)))
    row0 = max(0, int(math.floor(raw.row_off)))
    col1 = min(source.width, int(math.ceil(raw.col_off + raw.width)))
    row1 = min(source.height, int(math.ceil(raw.row_off + raw.height)))
    if col1 <= col0 or row1 <= row0:
        return 0.0, 0, 0
    native_width, native_height = col1 - col0, row1 - row0
    scale = min(1.0, max_side / max(native_width, native_height))
    out_width = max(1, int(math.ceil(native_width * scale)))
    out_height = max(1, int(math.ceil(native_height * scale)))
    window = Window(col0, row0, native_width, native_height)
    data = source.read(
        indexes=(1, 2, 3, 4),
        window=window,
        out_shape=(4, out_height, out_width),
        resampling=rasterio.enums.Resampling.nearest,
        masked=False,
    )
    bounds = rasterio.windows.bounds(window, source.transform)
    sample_transform = from_bounds(*bounds, out_width, out_height)
    inside = geometry_mask(
        [geometry],
        out_shape=(out_height, out_width),
        transform=sample_transform,
        invert=True,
        all_touched=True,
    )
    geometry_pixels = int(inside.sum())
    if geometry_pixels == 0:
        return 0.0, 0, 0
    valid = np.any(data != 0, axis=0)
    valid_pixels = int((valid & inside).sum())
    return valid_pixels / geometry_pixels, valid_pixels, geometry_pixels


def load_source_polygons(pattern_root: Path) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    frames: list[gpd.GeoDataFrame] = []
    source_rows: list[dict] = []
    for file_index, path in enumerate(sorted(pattern_root.rglob("*.shp")), 1):
        frame, encoding = read_vector_auto(path)
        type_column = find_column(frame, "TYPE24")
        if not type_column:
            source_rows.append(
                {"source_path": str(path), "status": "skipped_no_TYPE24", "features": len(frame), "encoding": encoding}
            )
            continue
        if frame.crs is None:
            source_rows.append(
                {"source_path": str(path), "status": "skipped_no_crs", "features": len(frame), "encoding": encoding}
            )
            continue
        frame = clean_geometry(frame, str(path))
        frame = frame.to_crs(TARGET_CRS)
        source_rows_index = frame.index.astype(str)
        frame = frame.reset_index(drop=True)
        reserve_column = find_column(frame, "ZRBHDMC")
        alt_reserve_column = find_column(frame, "PA_STD")
        compact = gpd.GeoDataFrame(
            {
                "source_feature_id": [f"S{file_index:03d}_{int(idx):07d}" for idx in source_rows_index],
                "source_path": str(path),
                "source_row": list(source_rows_index),
                "TYPE24": frame[type_column].astype("string").str.strip(),
                "ZRBHDMC": frame[reserve_column].astype("string") if reserve_column else pd.Series(pd.NA, index=frame.index, dtype="string"),
                "PA_STD": frame[alt_reserve_column].astype("string") if alt_reserve_column else pd.Series(pd.NA, index=frame.index, dtype="string"),
            },
            geometry=frame.geometry,
            crs=TARGET_CRS,
        )
        frames.append(compact)
        source_rows.append(
            {"source_path": str(path), "status": "loaded", "features": len(compact), "encoding": encoding}
        )
        LOGGER.info("Loaded %s: %d polygons", path.name, len(compact))
    if not frames:
        raise RuntimeError("No usable pattern shapefiles were loaded")
    merged = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=TARGET_CRS)
    merged["class_code"] = merged["TYPE24"].map(CLASS_MAP).fillna(255).astype("uint16")
    merged["label_status"] = np.where(
        merged["TYPE24"].isin(EXCLUDED_TYPES),
        "ignore",
        np.where(merged["TYPE24"].isin(CLASS_MAP), "target", "unknown"),
    )
    return merged, pd.DataFrame(source_rows)


def spatially_associate(
    patterns: gpd.GeoDataFrame,
    footprints: gpd.GeoDataFrame,
    tiled_image_dir: Path,
    max_validity_side: int,
    min_valid_pixels: int,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Associate every polygon with every intersecting scene, ignoring image fields."""
    joined = gpd.sjoin(
        patterns,
        footprints[["scene_id", "geometry"]],
        how="left",
        predicate="intersects",
    ).drop(columns=["index_right"], errors="ignore")
    unmatched = joined[joined["scene_id"].isna()].copy()
    matched = joined[joined["scene_id"].notna()].copy()
    matched["scene_id"] = matched["scene_id"].astype(str)

    accepted_parts: list[gpd.GeoDataFrame] = []
    audit_rows: list[dict] = []
    for scene_id, group in matched.groupby("scene_id", sort=True):
        image_path = tiled_image_dir / f"scene_{scene_id}_image.tif"
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        accepted_indices: list[int] = []
        with rasterio.open(image_path) as source:
            image_crs_group = group.to_crs(source.crs)
            for original_idx, projected_row in zip(group.index, image_crs_group.itertuples(index=False)):
                fraction, valid_pixels, geometry_pixels = polygon_image_valid_fraction(
                    source, projected_row.geometry, max_validity_side
                )
                keep = valid_pixels >= min_valid_pixels
                if keep:
                    accepted_indices.append(original_idx)
                audit_rows.append(
                    {
                        "source_feature_id": group.at[original_idx, "source_feature_id"],
                        "scene_id": scene_id,
                        "TYPE24": group.at[original_idx, "TYPE24"],
                        "accepted": keep,
                        "valid_fraction_estimate": round(fraction, 6),
                        "valid_pixels_sampled": valid_pixels,
                        "geometry_pixels_sampled": geometry_pixels,
                        "reason": "accepted" if keep else "black_or_no_image_pixels",
                    }
                )
        if accepted_indices:
            accepted_parts.append(group.loc[accepted_indices].copy())
        LOGGER.info(
            "Matched scene %s: %d/%d polygon associations retained",
            scene_id,
            len(accepted_indices),
            len(group),
        )

    if not unmatched.empty:
        audit_rows.extend(
            {
                "source_feature_id": row.source_feature_id,
                "scene_id": "",
                "TYPE24": row.TYPE24,
                "accepted": False,
                "valid_fraction_estimate": 0.0,
                "valid_pixels_sampled": 0,
                "geometry_pixels_sampled": 0,
                "reason": "no_spatially_intersecting_scene",
            }
            for row in unmatched.itertuples(index=False)
        )
    if not accepted_parts:
        raise RuntimeError("No polygon-to-image associations survived validity checking")
    accepted = gpd.GeoDataFrame(pd.concat(accepted_parts, ignore_index=True), crs=TARGET_CRS)
    accepted["association_id"] = [f"A{i + 1:07d}" for i in range(len(accepted))]
    # ``read_vectors`` expects a scene field and deliberately recomputes class_code.
    columns = [
        "association_id",
        "source_feature_id",
        "source_path",
        "source_row",
        "TYPE24",
        "class_code",
        "label_status",
        "scene_id",
        "ZRBHDMC",
        "PA_STD",
        "geometry",
    ]
    return accepted[columns], pd.DataFrame(audit_rows)


def write_gpkg(frame: gpd.GeoDataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.gpkg")
    if tmp.exists():
        tmp.unlink()
    frame.to_file(tmp, layer="patterns", driver="GPKG", encoding="UTF-8", index=False)
    tmp.replace(path)


def audit_image_products(scenes: dict[str, SceneInfo], image_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for scene_id, source_scene in sorted(scenes.items()):
        path = image_dir / f"scene_{scene_id}_image.tif"
        with rasterio.open(path) as product:
            rows.append(
                {
                    "scene_id": scene_id,
                    "path": str(path),
                    "compression": product.profile.get("compress") or "NONE",
                    "tiled": product.is_tiled,
                    "block_shapes": json.dumps(product.block_shapes),
                    "hardlink_count": os.stat(path).st_nlink,
                    "grid_matches_source": (
                        product.width == source_scene.width
                        and product.height == source_scene.height
                        and product.count == source_scene.count
                        and product.dtypes[0] == source_scene.dtype
                        and product.transform == source_scene.transform
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--image-root", default=r"G:\长江2024高分\高分影像")
    parser.add_argument("--pattern-root", default=r"G:\长江2024高分\图斑")
    parser.add_argument("--output-dir", default="data/dataset_multisensor")
    parser.add_argument("--mode", choices=("catalog", "prepare"), default="prepare")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--copy-strip-rows", type=int, default=512)
    parser.add_argument("--compression", choices=("NONE", "ZSTD", "DEFLATE", "LZW"), default="NONE")
    parser.add_argument("--validity-max-side", type=int, default=512)
    parser.add_argument("--min-valid-pixels", type=int, default=1)
    parser.add_argument("--overwrite-images", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    configure_logging(args.verbose)
    output_dir = Path(args.output_dir)
    source_dir = output_dir / "sources"
    audit_dir = output_dir / "audit" / "source_matching"
    image_dir = output_dir / "images"
    source_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    scenes, selected_frame, duplicate_frame = discover_and_select_images(Path(args.image_root))
    selected_frame.to_csv(source_dir / "scenes_selected.csv", index=False, encoding="utf-8-sig")
    duplicate_frame.to_csv(source_dir / "duplicate_scenes.csv", index=False, encoding="utf-8-sig")
    footprints = scene_footprints(scenes)
    footprints.to_file(source_dir / "scene_footprints.gpkg", layer="footprints", driver="GPKG", index=False)
    patterns, source_files = load_source_polygons(Path(args.pattern_root))
    source_files.to_csv(source_dir / "pattern_sources.csv", index=False, encoding="utf-8-sig")
    patterns.drop(columns="geometry").groupby(["TYPE24", "class_code", "label_status"], dropna=False).size().rename(
        "feature_count"
    ).reset_index().to_csv(source_dir / "source_class_counts.csv", index=False, encoding="utf-8-sig")
    LOGGER.info("Catalogued %d scenes and %d source polygons", len(scenes), len(patterns))

    if args.mode == "catalog":
        return 0

    for index, scene in enumerate(scenes.values(), 1):
        LOGGER.info("Image %d/%d", index, len(scenes))
        write_tiled_image(
            scene,
            image_dir / f"scene_{scene.scene_id}_image.tif",
            args.block_size,
            args.compression,
            args.copy_strip_rows,
            build_overviews=False,
            overwrite=args.overwrite_images,
        )
    image_products = audit_image_products(scenes, image_dir)
    image_products.to_csv(source_dir / "image_products.csv", index=False, encoding="utf-8-sig")

    associated, association_audit = spatially_associate(
        patterns,
        footprints,
        image_dir,
        args.validity_max_side,
        args.min_valid_pixels,
    )
    association_audit.to_csv(audit_dir / "polygon_scene_associations.csv", index=False, encoding="utf-8-sig")
    write_gpkg(associated, source_dir / "patterns_merged.gpkg")
    association_summary = (
        association_audit.groupby(["accepted", "reason"], dropna=False).size().rename("count").reset_index()
    )
    association_summary.to_csv(audit_dir / "association_summary.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "source_image_root": str(Path(args.image_root)),
        "source_pattern_root": str(Path(args.pattern_root)),
        "image_reference_fields_used": False,
        "matching_policy": "all spatially intersecting GF scenes, then reject associations with no sampled non-black pixels",
        "image_tiling_request": {
            "block_size": args.block_size,
            "compression": args.compression,
            "resampled": False,
            "radiometrically_modified": False,
            "band_order": ["red", "green", "blue", "nir"],
        },
        "actual_image_compression_counts": image_products["compression"].value_counts().to_dict(),
        "all_output_grids_match_sources": bool(image_products["grid_matches_source"].all()),
        "scene_count": len(scenes),
        "source_polygon_count": len(patterns),
        "accepted_association_count": len(associated),
        "class_map": CLASS_MAP,
        "excluded_types": sorted(EXCLUDED_TYPES),
    }
    (source_dir / "source_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOGGER.info("Wrote %d valid polygon-scene associations", len(associated))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        LOGGER.error("Interrupted; complete files are retained and the command is resumable")
        raise SystemExit(130)
