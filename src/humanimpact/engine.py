from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable

import torch

from .metrics import SegmentationMetrics


LOGGER = logging.getLogger("humanimpact.engine")


def extract_logits(output):
    if isinstance(output, dict):
        return output["out"]
    return output


def autocast_context(device: torch.device, amp_mode: str):
    if device.type != "cuda" or amp_mode == "none":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def run_epoch(
    model,
    loader,
    criterion,
    device: torch.device,
    class_names: list[str],
    ignore_index: int,
    amp_mode: str,
    optimizer=None,
    scaler=None,
    accumulation_steps: int = 1,
    grad_clip: float | None = None,
    log_interval: int = 20,
    max_steps: int | None = None,
    batch_log_callback: Callable[[int, float], None] | None = None,
    global_step_start: int = 0,
) -> dict:
    training = optimizer is not None
    model.train(training)
    metrics = SegmentationMetrics(len(class_names), ignore_index, class_names)
    total_loss = 0.0
    interval_loss = 0.0
    interval_batches = 0
    batches = 0
    start = time.time()
    if training:
        optimizer.zero_grad(set_to_none=True)

    for step, (images, masks, _) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with autocast_context(device, amp_mode):
                logits = extract_logits(model(images))
                loss = criterion(logits, masks)
                scaled_loss = loss / accumulation_steps
            if training:
                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                should_step = (step + 1) % accumulation_steps == 0 or step + 1 == len(loader)
                if should_step:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach())
        interval_loss += float(loss.detach())
        interval_batches += 1
        batches += 1
        metrics.update(logits.detach(), masks)
        requested_steps = len(loader) if max_steps is None else min(len(loader), max_steps)
        should_log = (log_interval and (step + 1) % log_interval == 0) or step + 1 == requested_steps
        if training and should_log:
            recent_loss = interval_loss / max(interval_batches, 1)
            LOGGER.info("step %d/%d | loss %.4f", step + 1, len(loader), recent_loss)
            if batch_log_callback is not None:
                batch_log_callback(global_step_start + step + 1, recent_loss)
            interval_loss = 0.0
            interval_batches = 0

    result = metrics.compute()
    result["loss"] = total_loss / max(batches, 1)
    result["batches"] = batches
    result["seconds"] = time.time() - start
    return result
