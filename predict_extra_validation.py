#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from humanimpact.full_inference import run_full_boundary_inference  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full sliding-window inference inside a vector boundary")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image-dir", default="data/extra_validation")
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="Explicit TIFF path; repeat for multiple images. Overrides --image-dir.",
    )
    parser.add_argument("--boundary", default="data/extra_validation/边界.shp")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-overview-dimension", type=int, default=2200)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.image:
        image_paths = [Path(path) for path in args.image]
    else:
        image_paths = sorted(
            path for path in Path(args.image_dir).iterdir() if path.suffix.lower() in {".tif", ".tiff"}
        )
    if not image_paths:
        raise FileNotFoundError(f"No TIFF images found in {args.image_dir}")
    summary = run_full_boundary_inference(
        checkpoint_path=args.checkpoint,
        image_paths=image_paths,
        boundary_path=args.boundary,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        max_overview_dimension=args.max_overview_dimension,
        device_name=args.device,
    )
    for result in summary["results"]:
        print(Path(result["prediction"]).resolve())
        print(Path(result["overview"]).resolve())
    print((Path(args.output_dir) / "summary.json").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
