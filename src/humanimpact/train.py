from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from .config import load_config
from .data import build_dataloaders
from .engine import run_epoch
from .extra_validation import run_extra_validation_sites
from .losses import CombinedSegmentationLoss
from .models import build_model
from .visualization import generate_validation_visualizations


LOGGER = logging.getLogger("humanimpact.train")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def append_history(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--manifest", default=None, help="Override data.manifest")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run two train steps and one validation step")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    config = load_config(args.config)
    if args.manifest:
        config["data"]["manifest"] = args.manifest
    if args.batch_size is not None:
        config.setdefault("loader", {})["batch_size"] = args.batch_size
        config["loader"]["val_batch_size"] = args.batch_size
    if args.num_workers is not None:
        config.setdefault("loader", {})["num_workers"] = args.num_workers
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(config.get("cudnn_benchmark", True))
        torch.set_float32_matmul_precision(config.get("matmul_precision", "high"))
    LOGGER.info("device=%s | torch=%s", device, torch.__version__)

    train_loader, val_loader, manifest = build_dataloaders(config)
    model = build_model(config["model"]).to(device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    LOGGER.info("model=%s | trainable_parameters=%.2fM", config["model"]["name"], trainable / 1e6)
    LOGGER.info("manifest=%d | train=%d | val=%d", len(manifest), len(train_loader.dataset), len(val_loader.dataset))

    train_config = config["train"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.get("learning_rate", 3e-4)),
        weight_decay=float(train_config.get("weight_decay", 1e-4)),
    )
    epochs = 1 if args.smoke else int(train_config.get("epochs", 60))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=float(train_config.get("min_learning_rate", 1e-6))
    )
    class_names = list(config["classes"])
    ignore_index = int(config.get("ignore_index", 255))
    criterion = CombinedSegmentationLoss(config.get("loss", {}), len(class_names), ignore_index).to(device)
    amp_mode = str(train_config.get("amp", "bf16" if device.type == "cuda" else "none")).lower()
    if amp_mode == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        LOGGER.warning("BF16 is not supported; falling back to FP16")
        amp_mode = "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_mode == "fp16"))
    scaler = scaler if scaler.is_enabled() else None

    experiment = config.get("experiment", {})
    run_name = experiment.get("name", "baseline") + ("_smoke" if args.smoke else "")
    run_dir = Path(experiment.get("output_dir", "runs")) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump({key: value for key, value in config.items() if not key.startswith("_")}, stream, allow_unicode=True, sort_keys=False)

    tensorboard_config = config.get("tensorboard", {})
    writer = None
    if bool(tensorboard_config.get("enabled", True)):
        tensorboard_dir = run_dir / tensorboard_config.get("subdir", "tensorboard")
        writer = SummaryWriter(
            log_dir=tensorboard_dir,
            flush_secs=int(tensorboard_config.get("flush_secs", 10)),
        )
        LOGGER.info("tensorboard_logdir=%s", tensorboard_dir.resolve())

    start_epoch = 0
    best_score = -1.0
    early_stopping_best_score = -1.0
    epochs_without_improvement = 0
    resume_path = args.resume or train_config.get("resume")
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_score", -1.0))
        early_stopping_best_score = float(checkpoint.get("early_stopping_best_score", best_score))
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        LOGGER.info("Resumed from %s at epoch %d", resume_path, start_epoch)
        checkpoint = None

    early_stopping_patience = int(train_config.get("early_stopping_patience", 0))
    early_stopping_min_delta = float(train_config.get("early_stopping_min_delta", 0.0))

    try:
        for epoch in range(start_epoch, epochs):
            current_lr = optimizer.param_groups[0]["lr"]
            LOGGER.info("epoch %d/%d | lr %.3e", epoch + 1, epochs, current_lr)

            def log_training_batch(global_step: int, batch_loss: float) -> None:
                if writer is not None:
                    writer.add_scalar("loss/train_batch", batch_loss, global_step)
                    writer.add_scalar("learning_rate/batch", current_lr, global_step)

            train_result = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                class_names,
                ignore_index,
                amp_mode,
                optimizer=optimizer,
                scaler=scaler,
                accumulation_steps=int(train_config.get("accumulation_steps", 1)),
                grad_clip=float(train_config.get("grad_clip", 1.0)),
                log_interval=int(train_config.get("log_interval", 20)),
                max_steps=2 if args.smoke else None,
                batch_log_callback=log_training_batch,
                global_step_start=epoch * len(train_loader),
            )
            with torch.no_grad():
                val_result = run_epoch(
                    model,
                    val_loader,
                    criterion,
                    device,
                    class_names,
                    ignore_index,
                    amp_mode,
                    max_steps=1 if args.smoke else None,
                )
            scheduler.step()
            score = float(val_result["foreground_miou"])
            previous_best = best_score
            improved = score > early_stopping_best_score + early_stopping_min_delta
            if improved:
                early_stopping_best_score = score
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            best_score = max(best_score, score)
            LOGGER.info(
                "epoch %d | train_loss %.4f | val_loss %.4f | val_mIoU %.4f | val_macroF1 %.4f",
                epoch + 1,
                train_result["loss"],
                val_result["loss"],
                score,
                val_result["macro_f1"],
            )
            LOGGER.info("validation per class: %s", json.dumps(val_result["per_class"], ensure_ascii=False))

            if writer is not None:
                writer.add_scalar("loss/train_epoch", train_result["loss"], epoch + 1)
                writer.add_scalar("loss/validation_epoch", val_result["loss"], epoch + 1)
                writer.add_scalar("metrics/train_foreground_mIoU", train_result["foreground_miou"], epoch + 1)
                writer.add_scalar("metrics/validation_foreground_mIoU", score, epoch + 1)
                writer.add_scalar("metrics/train_macro_F1", train_result["macro_f1"], epoch + 1)
                writer.add_scalar("metrics/validation_macro_F1", val_result["macro_f1"], epoch + 1)
                writer.add_scalar("learning_rate/epoch", current_lr, epoch + 1)
                writer.add_scalar("early_stopping/epochs_without_improvement", epochs_without_improvement, epoch + 1)
                for class_name, class_metrics in val_result["per_class"].items():
                    for metric_name in ("iou", "f1", "precision", "recall"):
                        value = class_metrics.get(metric_name)
                        if value is not None:
                            writer.add_scalar(
                                f"validation_by_class/{metric_name}/{class_name}",
                                value,
                                epoch + 1,
                            )
                writer.flush()

            payload = {
                "epoch": epoch,
                "model_name": config["model"]["name"],
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": best_score,
                "early_stopping_best_score": early_stopping_best_score,
                "epochs_without_improvement": epochs_without_improvement,
                "config": config,
                "validation": val_result,
            }
            save_checkpoint(run_dir / "latest.pt", payload)
            if score > previous_best:
                save_checkpoint(run_dir / "best.pt", payload)
            append_history(
                run_dir / "history.csv",
                {
                    "epoch": epoch + 1,
                    "learning_rate": current_lr,
                    "train_loss": train_result["loss"],
                    "val_loss": val_result["loss"],
                    "val_foreground_miou": score,
                    "val_macro_f1": val_result["macro_f1"],
                    "epochs_without_improvement": epochs_without_improvement,
                },
            )
            if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
                LOGGER.info(
                    "early stopping at epoch %d: validation mIoU did not improve by %.4f for %d epochs",
                    epoch + 1,
                    early_stopping_min_delta,
                    early_stopping_patience,
                )
                break
    finally:
        if writer is not None:
            writer.close()

    visualization_config = config.get("validation_visualization", {})
    extra_validation_config = config.get("extra_validation", {})
    best_checkpoint = run_dir / "best.pt"
    postprocessing_enabled = bool(visualization_config.get("enabled", False)) or bool(
        extra_validation_config.get("enabled", False)
    )
    if not args.smoke and best_checkpoint.exists() and postprocessing_enabled:
        # Release training-only state before loading the best model for inference.
        model = None
        optimizer = None
        scheduler = None
        criterion = None
        payload = None
        train_result = None
        val_result = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not args.smoke and bool(visualization_config.get("enabled", False)):
        if best_checkpoint.exists():
            output_dir = run_dir / visualization_config.get("subdir", "valid_tiles")
            LOGGER.info("generating validation prediction figures in %s", output_dir.resolve())
            try:
                paths = generate_validation_visualizations(
                    checkpoint_path=best_checkpoint,
                    output_dir=output_dir,
                    num_tiles=int(visualization_config.get("num_tiles", 40)),
                    tiles_per_figure=int(visualization_config.get("tiles_per_figure", 8)),
                    seed=int(visualization_config.get("seed", seed)),
                    min_target_pixels=int(visualization_config.get("min_target_pixels", 64)),
                    device_name=str(device),
                )
                LOGGER.info("generated %d validation prediction figures", len(paths))
            except Exception:
                LOGGER.exception("validation prediction visualization failed; checkpoints remain valid")

    if not args.smoke and bool(extra_validation_config.get("enabled", False)):
        if best_checkpoint.exists():
            output_dir = run_dir / extra_validation_config.get("subdir", "extra_validation")
            LOGGER.info("running fixed extra-validation sites in %s", output_dir.resolve())
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                result = run_extra_validation_sites(
                    checkpoint_path=best_checkpoint,
                    sites_config_path=extra_validation_config.get(
                        "sites_config", "configs/extra_validation_sites.yaml"
                    ),
                    output_root=output_dir,
                    patch_size=int(extra_validation_config.get("patch_size", 512)),
                    stride=int(extra_validation_config.get("stride", 384)),
                    batch_size=int(extra_validation_config.get("batch_size", 16)),
                    max_overview_dimension=int(extra_validation_config.get("max_overview_dimension", 2200)),
                    device_name=str(device),
                    continue_on_error=True,
                )
                LOGGER.info(
                    "extra validation finished: %d successful, %d failed",
                    result["successful_sites"],
                    result["failed_sites"],
                )
            except Exception:
                LOGGER.exception("extra validation failed; checkpoints remain valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
