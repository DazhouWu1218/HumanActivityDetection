#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from humanimpact.extra_validation import run_extra_validation_sites  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a checkpoint on the fixed extra-validation sites")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sites-config", default="configs/extra_validation_sites.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-overview-dimension", type=int, default=2200)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint.parent / "extra_validation"
    result = run_extra_validation_sites(
        checkpoint_path=checkpoint,
        sites_config_path=args.sites_config,
        output_root=output_dir,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        max_overview_dimension=args.max_overview_dimension,
        device_name=args.device,
        continue_on_error=args.continue_on_error,
    )
    for site in result["results"]:
        print(f"{site['status']}\t{site['name']}\t{site.get('output_dir', site.get('error', ''))}")
    print((output_dir / "extra_validation_summary.json").resolve())
    return 0 if result["failed_sites"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
