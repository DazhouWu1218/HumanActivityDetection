#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from humanimpact.data import build_dataloaders  # noqa: E402
from humanimpact.config import load_config  # noqa: E402
from humanimpact.engine import run_epoch  # noqa: E402
from humanimpact.losses import CombinedSegmentationLoss  # noqa: E402
from humanimpact.models import build_model  # noqa: E402
from humanimpact.train import choose_device  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None, help="Override runtime data/loader/loss settings")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = copy.deepcopy(checkpoint["config"])
    if args.config:
        runtime_config = load_config(args.config)
        for section in ("data", "loader", "loss"):
            if section in runtime_config:
                config[section] = copy.deepcopy(runtime_config[section])
    if args.manifest:
        config["data"]["manifest"] = args.manifest
    # Checkpoint parameters replace every model parameter, so downloading or
    # loading backbone initialization weights during evaluation is unnecessary.
    config["model"]["pretrained_backbone"] = False
    _, val_loader, manifest = build_dataloaders(config)
    model = build_model(config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    class_names = list(config["classes"])
    ignore_index = int(config.get("ignore_index", 255))
    criterion = CombinedSegmentationLoss(config.get("loss", {}), len(class_names), ignore_index).to(device)
    amp_mode = str(config.get("train", {}).get("amp", "bf16" if device.type == "cuda" else "none")).lower()
    if amp_mode == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        amp_mode = "fp16"
    with torch.no_grad():
        result = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            class_names,
            ignore_index,
            amp_mode,
        )
    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "manifest": str(Path(config["data"]["manifest"]).resolve()),
        "manifest_rows": int(len(manifest)),
        "validation_rows": int(len(val_loader.dataset)),
        "metrics": result,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
