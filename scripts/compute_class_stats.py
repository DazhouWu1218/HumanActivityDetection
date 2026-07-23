#!/usr/bin/env python
"""Count label pixels in manifest windows and suggest conservative CE weights."""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Optional training YAML; applies its label_remap")
    parser.add_argument("--root", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    label_lut = np.arange(256, dtype=np.uint8)
    if args.config:
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        data_config = config["data"]
        root = Path(args.root or data_config["root"])
        manifest_path = Path(args.manifest or data_config.get("manifest", root / "manifests" / "samples.csv"))
        class_names = list(config["classes"])
        for source, target in data_config.get("label_remap", {}).items():
            label_lut[int(source)] = int(target)
        default_output = root / "audit" / "class_pixel_stats_model.json"
    else:
        root = Path(args.root or "data/dataset")
        manifest_path = Path(args.manifest or root / "manifests" / "samples.csv")
        class_names = [
            "background",
            "agriculture",
            "aquaculture",
            "residential_and_other",
            "tourism",
            "industrial",
            "transport",
            "energy",
            "mining",
        ]
        default_output = root / "audit" / "class_pixel_stats.json"
    frame = pd.read_csv(manifest_path, encoding="utf-8-sig", dtype={"scene_id": str})
    frame = frame[frame["split"] == args.split]
    if frame.empty:
        raise ValueError(f"No samples in split {args.split!r}")

    counts = np.zeros(256, dtype=np.int64)
    handles: OrderedDict[str, rasterio.io.DatasetReader] = OrderedDict()
    for step, row in enumerate(frame.itertuples(index=False), 1):
        scene_id = str(row.scene_id)
        path = root / "labels" / f"scene_{scene_id}_label.tif"
        key = str(path)
        source = handles.pop(key, None) or rasterio.open(path)
        handles[key] = source
        while len(handles) > 8:
            _, old = handles.popitem(last=False)
            old.close()
        window = Window(int(row.col_off), int(row.row_off), int(row.width), int(row.height))
        label = source.read(1, window=window, masked=False)
        label = label_lut[label]
        counts += np.bincount(label.ravel(), minlength=256)
        if step % 1000 == 0:
            print(f"processed {step}/{len(frame)} windows")
    for source in handles.values():
        source.close()

    class_counts = counts[: len(class_names)].astype(np.float64)
    valid_pixels = float(class_counts.sum())
    frequencies = class_counts / max(valid_pixels, 1.0)
    foreground_median = float(np.median(frequencies[1:]))
    weights = np.sqrt(foreground_median / np.maximum(frequencies, 1e-12))
    weights[0] = min(weights[0], 0.25)
    weights = np.clip(weights, 0.25, 3.0)
    report = {
        "split": args.split,
        "windows": len(frame),
        "valid_pixels": int(valid_pixels),
        "ignore_pixels": int(counts[255]),
        "classes": {
            name: {
                "pixels": int(class_counts[index]),
                "frequency": float(frequencies[index]),
                "suggested_ce_weight": float(weights[index]),
            }
            for index, name in enumerate(class_names)
        },
        "suggested_ce_weights": [round(float(value), 4) for value in weights],
        "note": "Sqrt inverse-frequency weights, foreground-median normalized and clipped to [0.25, 3].",
    }
    output = Path(args.output) if args.output else default_output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
