#!/usr/bin/env python
"""Run structural and pixel-level QA for the rebuilt dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", default="data/dataset/images")
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--random-windows", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    rebuilt = Path(args.dataset_dir)
    manifest = pd.read_csv(
        rebuilt / "manifests" / "samples.csv", dtype={"scene_id": str, "reserve_id": str}
    )
    scene_ids = sorted(manifest["scene_id"].unique())
    report: dict[str, object] = {
        "samples": len(manifest),
        "scenes": len(scene_ids),
        "scene_split_leakage": int((manifest.groupby("scene_id")["split"].nunique() > 1).sum()),
        "reserve_split_leakage": int((manifest.groupby("reserve_id")["split"].nunique() > 1).sum()),
        "samples_by_split_class": {
            f"{split}:{int(code)}": int(count)
            for (split, code), count in manifest.groupby(["split", "anchor_class"]).size().items()
        },
    }

    invalid_not_ignore = 0
    unexpected_label_pixels = 0
    grid_mismatches: list[str] = []
    for scene_id in scene_ids:
        image_path = image_dir / f"scene_{scene_id}_image.tif"
        label_path = rebuilt / "labels" / f"scene_{scene_id}_label.tif"
        valid_path = rebuilt / "valid_masks" / f"scene_{scene_id}_valid.tif"
        with rasterio.open(image_path) as image, rasterio.open(label_path) as label, rasterio.open(
            valid_path
        ) as valid:
            grids = {(src.width, src.height, str(src.crs), tuple(src.transform)) for src in (image, label, valid)}
            if len(grids) != 1:
                grid_mismatches.append(scene_id)
            for _, window in label.block_windows(1):
                label_values = label.read(1, window=window, masked=False)
                valid_values = valid.read(1, window=window, masked=False)
                invalid_not_ignore += int(np.count_nonzero((valid_values == 0) & (label_values != 255)))
                unexpected_label_pixels += int(
                    np.count_nonzero(~np.isin(label_values, np.asarray([*range(9), 255], dtype=np.uint8)))
                )

    rng = np.random.default_rng(args.seed)
    sample_n = min(args.random_windows, len(manifest))
    sampled = manifest.iloc[rng.choice(len(manifest), sample_n, replace=False)]
    valid_mask_disagreements = 0
    for scene_id, group in sampled.groupby("scene_id"):
        with rasterio.open(
            image_dir / f"scene_{scene_id}_image.tif"
        ) as image, rasterio.open(rebuilt / "valid_masks" / f"scene_{scene_id}_valid.tif") as valid:
            for row in group.itertuples(index=False):
                window = Window(int(row.col_off), int(row.row_off), int(row.width), int(row.height))
                derived = np.any(image.read(window=window, masked=False) != 0, axis=0)
                stored = valid.read(1, window=window, masked=False) == 1
                valid_mask_disagreements += int(np.count_nonzero(derived != stored))

    report.update(
        {
            "grid_mismatches": grid_mismatches,
            "invalid_image_pixels_not_ignore": invalid_not_ignore,
            "unexpected_label_pixels": unexpected_label_pixels,
            "valid_mask_disagreements_in_sample": valid_mask_disagreements,
            "accepted_samples_with_black_pixels": int((manifest["black_pixels"] > 0).sum()),
            "minimum_image_valid_fraction_by_anchor": {
                str(int(code)): float(value)
                for code, value in manifest.groupby("anchor_class")["image_valid_fraction"].min().items()
            },
        }
    )
    passed = (
        report["scene_split_leakage"] == 0
        and report["reserve_split_leakage"] == 0
        and not grid_mismatches
        and invalid_not_ignore == 0
        and unexpected_label_pixels == 0
        and valid_mask_disagreements == 0
    )
    report["passed"] = passed
    output = rebuilt / "audit" / "audit_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
