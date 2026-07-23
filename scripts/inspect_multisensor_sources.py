#!/usr/bin/env python
"""Inventory multisensor imagery, activity polygons, and reserve boundaries."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio


SCENE_RE = re.compile(r"L1A(\d+)", re.IGNORECASE)
SENSOR_RE = re.compile(r"^(GF\d+)", re.IGNORECASE)


def parse_scene(path: Path) -> tuple[str, str]:
    scene_match = SCENE_RE.search(path.name)
    sensor_match = SENSOR_RE.search(path.name)
    return (
        scene_match.group(1) if scene_match else "",
        sensor_match.group(1).upper() if sensor_match else "UNKNOWN",
    )


def json_value(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def read_vector_auto(path: Path) -> tuple[gpd.GeoDataFrame, str]:
    errors: list[Exception] = []
    for encoding in ("UTF-8", "GB18030"):
        try:
            return gpd.read_file(path, encoding=encoding), encoding
        except UnicodeDecodeError as exc:
            errors.append(exc)
    raise errors[-1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-root", default=r"G:\长江2024高分\高分影像")
    parser.add_argument("--pattern-root", default=r"G:\长江2024高分\图斑")
    parser.add_argument("--bound-shp", default=r"G:\长江2024高分\保护地边界\涉水保护地20280307.shp")
    parser.add_argument("--output-dir", default="data/source_inventory")
    args = parser.parse_args()

    image_root = Path(args.image_root)
    pattern_root = Path(args.pattern_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_rows: list[dict] = []
    image_errors: list[dict] = []
    image_paths = sorted(
        path for path in image_root.rglob("*") if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )
    for path in image_paths:
        scene_id, sensor = parse_scene(path)
        try:
            with rasterio.open(path) as src:
                image_rows.append(
                    {
                        "scene_id": scene_id,
                        "sensor": sensor,
                        "path": str(path),
                        "file_name": path.name,
                        "size_bytes": path.stat().st_size,
                        "width": src.width,
                        "height": src.height,
                        "band_count": src.count,
                        "dtype": ";".join(src.dtypes),
                        "crs": str(src.crs),
                        "res_x": abs(float(src.transform.a)),
                        "res_y": abs(float(src.transform.e)),
                        "min_x": float(src.bounds.left),
                        "min_y": float(src.bounds.bottom),
                        "max_x": float(src.bounds.right),
                        "max_y": float(src.bounds.top),
                        "nodata": src.nodata,
                        "compression": src.profile.get("compress"),
                        "block_shapes": json_value(src.block_shapes),
                        "overviews": json_value(src.overviews(1)),
                    }
                )
        except Exception as exc:
            image_errors.append({"path": str(path), "error": repr(exc)})

    image_frame = pd.DataFrame(image_rows)
    if not image_frame.empty:
        image_frame["duplicate_scene_count"] = image_frame.groupby("scene_id")["scene_id"].transform("size")
        image_frame = image_frame.sort_values(["sensor", "scene_id", "path"]).reset_index(drop=True)
    image_frame.to_csv(output_dir / "images.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(image_errors).to_csv(output_dir / "image_errors.csv", index=False, encoding="utf-8-sig")

    pattern_rows: list[dict] = []
    pattern_errors: list[dict] = []
    all_types: set[str] = set()
    for path in sorted(pattern_root.rglob("*.shp")):
        try:
            frame, encoding = read_vector_auto(path)
            type_values = sorted(str(value) for value in frame.get("TYPE24", pd.Series(dtype=object)).dropna().unique())
            all_types.update(type_values)
            scene_fields = [
                column
                for column in frame.columns
                if column != "geometry"
                and (
                    "GF" in column.upper()
                    or "L1" in column.upper()
                    or "景" in column
                    or column.upper().startswith("IMAGE")
                )
            ]
            scene_samples = {
                column: sorted(str(value) for value in frame[column].dropna().astype(str).unique())[:20]
                for column in scene_fields
            }
            pattern_rows.append(
                {
                    "path": str(path),
                    "relative_path": str(path.relative_to(pattern_root)),
                    "feature_count": len(frame),
                    "crs": str(frame.crs),
                    "encoding": encoding,
                    "columns": json_value(list(frame.columns)),
                    "type24_values": json_value(type_values),
                    "scene_fields": json_value(scene_fields),
                    "scene_samples": json_value(scene_samples),
                    "null_geometry_count": int(frame.geometry.isna().sum()),
                    "invalid_geometry_count": int((~frame.geometry.is_valid & frame.geometry.notna()).sum()),
                }
            )
        except Exception as exc:
            pattern_errors.append({"path": str(path), "error": repr(exc)})

    pd.DataFrame(pattern_rows).to_csv(output_dir / "patterns.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pattern_errors).to_csv(output_dir / "pattern_errors.csv", index=False, encoding="utf-8-sig")

    bound_path = Path(args.bound_shp)
    reserves = gpd.read_file(bound_path, encoding="UTF-8")
    reserve_summary = {
        "path": str(bound_path),
        "feature_count": len(reserves),
        "crs": str(reserves.crs),
        "columns": list(reserves.columns),
        "null_geometry_count": int(reserves.geometry.isna().sum()),
        "invalid_geometry_count": int((~reserves.geometry.is_valid & reserves.geometry.notna()).sum()),
    }

    summary = {
        "image_root": str(image_root),
        "image_count": len(image_frame),
        "unique_scene_count": int(image_frame["scene_id"].nunique()) if not image_frame.empty else 0,
        "images_by_sensor": image_frame.groupby("sensor").size().to_dict() if not image_frame.empty else {},
        "image_errors": image_errors,
        "pattern_root": str(pattern_root),
        "pattern_file_count": len(pattern_rows),
        "pattern_feature_count": int(sum(row["feature_count"] for row in pattern_rows)),
        "pattern_errors": pattern_errors,
        "type24_values": sorted(all_types),
        "reserve": reserve_summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # ``conda run`` may attach a legacy GBK console on Windows. ASCII-escaped
    # output keeps the inventory command reliable; summary.json remains UTF-8.
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
