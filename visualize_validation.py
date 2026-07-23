#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from humanimpact.visualization import generate_validation_visualizations  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--num-tiles", type=int, default=40)
    parser.add_argument("--tiles-per-figure", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-target-pixels", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    paths = generate_validation_visualizations(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        num_tiles=args.num_tiles,
        tiles_per_figure=args.tiles_per_figure,
        seed=args.seed,
        min_target_pixels=args.min_target_pixels,
        device_name=args.device,
    )
    for path in paths:
        print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
