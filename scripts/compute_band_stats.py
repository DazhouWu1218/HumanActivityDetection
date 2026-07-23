#!/usr/bin/env python
"""Estimate RGB-NIR normalization statistics from valid protected-area pixels."""

from __future__ import annotations

import argparse
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/dataset")
    parser.add_argument("--manifest", default="data/dataset/manifests/samples.csv")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-windows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bands", type=int, nargs="+", default=[1, 2, 3, 4])
    args = parser.parse_args()

    root = Path(args.root)
    frame = pd.read_csv(args.manifest, encoding="utf-8-sig", dtype={"scene_id": str})
    frame = frame[frame["split"] == args.split]
    if frame.empty:
        raise ValueError(f"No samples in split {args.split!r}")
    if len(frame) > args.max_windows:
        frame = frame.sample(args.max_windows, random_state=args.seed)

    handles: OrderedDict[str, rasterio.io.DatasetReader] = OrderedDict()

    def open_cached(path: Path):
        key = str(path)
        handle = handles.pop(key, None) or rasterio.open(path)
        handles[key] = handle
        while len(handles) > 8:
            _, old = handles.popitem(last=False)
            old.close()
        return handle

    total = np.zeros(len(args.bands), dtype=np.float64)
    total_sq = np.zeros(len(args.bands), dtype=np.float64)
    pixels = 0
    for step, row in enumerate(frame.itertuples(), start=1):
        scene_id = str(row.scene_id)
        image_path = root / "images" / f"scene_{scene_id}_image.tif"
        label_path = root / "labels" / f"scene_{scene_id}_label.tif"
        window = Window(int(row.col_off), int(row.row_off), int(row.width), int(row.height))
        image = open_cached(image_path).read(args.bands, window=window, masked=False).astype(np.float64) / 255.0
        label = open_cached(label_path).read(1, window=window, masked=False)
        valid = label != 255
        if valid.any():
            values = image[:, valid]
            total += values.sum(axis=1)
            total_sq += np.square(values).sum(axis=1)
            pixels += values.shape[1]
        if step % 100 == 0:
            print(f"processed {step}/{len(frame)} windows")
    for handle in handles.values():
        handle.close()
    if pixels == 0:
        raise RuntimeError("No valid pixels were found")
    mean = total / pixels
    variance = np.maximum(total_sq / pixels - np.square(mean), 0.0)
    std = np.sqrt(variance)
    print(f"valid_pixels: {pixels}")
    print("mean: [" + ", ".join(f"{value:.6f}" for value in mean) + "]")
    print("std:  [" + ", ".join(f"{value:.6f}" for value in std) + "]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
