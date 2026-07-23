#!/usr/bin/env python
"""Estimate per-scene RGB-NIR normalization from imagery-valid sample pixels."""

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
    parser.add_argument("--root", default="data/dataset")
    parser.add_argument("--manifest", default="data/dataset/manifests/samples.csv")
    parser.add_argument("--output", default="data/dataset/scene_stats.json")
    parser.add_argument("--max-windows-per-scene", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-std", type=float, default=0.03)
    args = parser.parse_args()

    root = Path(args.root)
    frame = pd.read_csv(args.manifest, encoding="utf-8-sig", dtype={"scene_id": str})
    scenes: dict[str, dict] = {}
    for scene_id, group in frame.groupby("scene_id", sort=True):
        if len(group) > args.max_windows_per_scene:
            # Stable but scene-specific seed avoids selecting identical row positions.
            scene_seed = args.seed + int(scene_id[-6:])
            group = group.sample(args.max_windows_per_scene, random_state=scene_seed)
        total = np.zeros(4, dtype=np.float64)
        total_sq = np.zeros(4, dtype=np.float64)
        pixels = 0
        image_path = root / "images" / f"scene_{scene_id}_image.tif"
        with rasterio.open(image_path) as source:
            for row in group.itertuples(index=False):
                window = Window(int(row.col_off), int(row.row_off), int(row.width), int(row.height))
                image = source.read([1, 2, 3, 4], window=window, masked=False).astype(np.float64) / 255.0
                valid = np.any(image != 0, axis=0)
                if not valid.any():
                    continue
                values = image[:, valid]
                total += values.sum(axis=1)
                total_sq += np.square(values).sum(axis=1)
                pixels += values.shape[1]
        if pixels == 0:
            raise RuntimeError(f"No imagery-valid pixels for scene {scene_id}")
        mean = total / pixels
        variance = np.maximum(total_sq / pixels - np.square(mean), 0.0)
        raw_std = np.sqrt(variance)
        std = np.maximum(raw_std, args.min_std)
        scenes[str(scene_id)] = {
            "split": str(group.iloc[0]["split"]),
            "windows": len(group),
            "valid_pixels": int(pixels),
            "mean": [round(float(value), 6) for value in mean],
            "std": [round(float(value), 6) for value in std],
            "raw_std": [round(float(value), 6) for value in raw_std],
        }
        print(scene_id, scenes[str(scene_id)])

    report = {
        "method": "per-scene mean/std over imagery-valid pixels from up to 200 accepted manifest windows",
        "bands": ["red", "green", "blue", "nir"],
        "value_scale": "source uint8 divided by 255",
        "min_std": args.min_std,
        "scenes": scenes,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(scenes)} scene statistics to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
