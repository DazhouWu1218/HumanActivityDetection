from __future__ import annotations

import json
import math
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


REQUIRED_MANIFEST_COLUMNS = {
    "sample_id",
    "scene_id",
    "split",
    "row_off",
    "col_off",
    "height",
    "width",
    "anchor_class",
}


class RasterWindowDataset(Dataset):
    """Read image/label windows lazily from aligned tiled GeoTIFFs."""

    def __init__(self, frame: pd.DataFrame, config: dict, augment: bool) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.root = Path(config["root"])
        self.image_template = config.get("image_template", "images/scene_{scene_id}_image.tif")
        self.label_template = config.get("label_template", "labels/scene_{scene_id}_label.tif")
        self.bands = tuple(int(value) for value in config.get("bands", [1, 2, 3, 4]))
        self.label_lut = np.arange(256, dtype=np.int64)
        for source, target in config.get("label_remap", {}).items():
            source_value = int(source)
            target_value = int(target)
            if not 0 <= source_value <= 255 or not 0 <= target_value <= 255:
                raise ValueError(f"label_remap values must be in [0, 255]: {source!r} -> {target!r}")
            self.label_lut[source_value] = target_value
        self.mean = np.asarray(config.get("mean", [0.5] * len(self.bands)), dtype=np.float32)[:, None, None]
        self.std = np.asarray(config.get("std", [0.25] * len(self.bands)), dtype=np.float32)[:, None, None]
        if len(self.mean) != len(self.bands) or len(self.std) != len(self.bands):
            raise ValueError("data.mean and data.std must match the number of selected bands")
        if np.any(self.std <= 0):
            raise ValueError("data.std values must be positive")
        self.normalization = str(config.get("normalization", "global")).lower()
        self.scene_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self.normalization == "scene":
            stats_path = Path(config.get("scene_stats", "scene_stats.json"))
            if not stats_path.is_absolute():
                stats_path = self.root / stats_path
            payload = json.loads(stats_path.read_text(encoding="utf-8"))
            for scene_id, values in payload.get("scenes", {}).items():
                mean = np.asarray(values["mean"], dtype=np.float32)[:, None, None]
                std = np.asarray(values["std"], dtype=np.float32)[:, None, None]
                if len(mean) != len(self.bands) or len(std) != len(self.bands) or np.any(std <= 0):
                    raise ValueError(f"Invalid normalization statistics for scene {scene_id}")
                self.scene_stats[str(scene_id)] = (mean, std)
        elif self.normalization == "none":
            # Keep only the deterministic uint8 -> [0, 1] scaling performed in
            # __getitem__. This is useful for already radiometrically balanced
            # products and avoids scene statistics being distorted by cloud or snow.
            self.mean = np.zeros((len(self.bands), 1, 1), dtype=np.float32)
            self.std = np.ones((len(self.bands), 1, 1), dtype=np.float32)
        elif self.normalization != "global":
            raise ValueError(f"Unknown data.normalization mode: {self.normalization!r}")
        self.augment = augment
        self.augmentation = config.get("augmentation", {})
        self.max_open_files = int(config.get("max_open_files_per_worker", 8))
        self._handles: OrderedDict[str, rasterio.io.DatasetReader] = OrderedDict()

    def __len__(self) -> int:
        return len(self.frame)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = OrderedDict()
        return state

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _open(self, path: Path):
        key = str(path)
        handle = self._handles.pop(key, None)
        if handle is None:
            handle = rasterio.open(path)
        self._handles[key] = handle
        while len(self._handles) > self.max_open_files:
            _, old = self._handles.popitem(last=False)
            old.close()
        return handle

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.augment:
            return image, mask
        if random.random() < float(self.augmentation.get("horizontal_flip_p", 0.5)):
            image = np.flip(image, axis=2)
            mask = np.flip(mask, axis=1)
        if random.random() < float(self.augmentation.get("vertical_flip_p", 0.5)):
            image = np.flip(image, axis=1)
            mask = np.flip(mask, axis=0)
        if random.random() < float(self.augmentation.get("rotate90_p", 0.5)):
            turns = random.randint(1, 3)
            image = np.rot90(image, turns, axes=(1, 2))
            mask = np.rot90(mask, turns, axes=(0, 1))
        if random.random() < float(self.augmentation.get("brightness_contrast_p", 0.3)):
            brightness = float(self.augmentation.get("brightness", 0.08))
            contrast = float(self.augmentation.get("contrast", 0.12))
            alpha = random.uniform(1.0 - contrast, 1.0 + contrast)
            beta = random.uniform(-brightness, brightness)
            image = np.clip(image * alpha + beta, 0.0, 1.0)
        return image, mask

    def _augment_normalized(self, image: np.ndarray) -> np.ndarray:
        """Apply radiometric jitter in scene-standard-deviation units.

        Applying a fixed raw-value offset before per-scene normalization can
        produce very different perturbation strengths for bright and dark
        scenes. This augmentation runs after normalization so its configured
        magnitudes have the same meaning for every scene and band.
        """
        if not self.augment:
            return image

        if random.random() < float(self.augmentation.get("normalized_spectral_p", 0.0)):
            global_gain_limit = float(self.augmentation.get("normalized_global_gain", 0.0))
            global_bias_limit = float(self.augmentation.get("normalized_global_bias", 0.0))
            channel_gain_limit = float(self.augmentation.get("normalized_channel_gain", 0.0))
            channel_bias_limit = float(self.augmentation.get("normalized_channel_bias", 0.0))

            global_gain = random.uniform(1.0 - global_gain_limit, 1.0 + global_gain_limit)
            global_bias = random.uniform(-global_bias_limit, global_bias_limit)
            channel_gain = np.asarray(
                [random.uniform(1.0 - channel_gain_limit, 1.0 + channel_gain_limit) for _ in self.bands],
                dtype=np.float32,
            )[:, None, None]
            channel_bias = np.asarray(
                [random.uniform(-channel_bias_limit, channel_bias_limit) for _ in self.bands],
                dtype=np.float32,
            )[:, None, None]
            image = image * (global_gain * channel_gain) + global_bias + channel_bias

        if random.random() < float(self.augmentation.get("normalized_noise_p", 0.0)):
            noise_std = float(self.augmentation.get("normalized_noise_std", 0.0))
            if noise_std > 0:
                image = image + np.random.normal(0.0, noise_std, size=image.shape).astype(np.float32)

        clip_value = float(self.augmentation.get("normalized_clip", 0.0))
        if clip_value > 0:
            image = np.clip(image, -clip_value, clip_value)
        return image

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        scene_id = str(row["scene_id"])
        image_path = self.root / self.image_template.format(scene_id=scene_id)
        label_path = self.root / self.label_template.format(scene_id=scene_id)
        window = Window(
            int(row["col_off"]),
            int(row["row_off"]),
            int(row["width"]),
            int(row["height"]),
        )
        image = self._open(image_path).read(indexes=self.bands, window=window, masked=False).astype(np.float32)
        mask = self._open(label_path).read(1, window=window, masked=False).astype(np.int64)
        if image.shape[1:] != mask.shape:
            raise RuntimeError(f"Image/label shape mismatch for sample {row['sample_id']}: {image.shape} vs {mask.shape}")
        image /= 255.0
        if np.any((mask < 0) | (mask > 255)):
            raise ValueError(f"Label outside [0, 255] for sample {row['sample_id']}")
        mask = self.label_lut[mask]
        image, mask = self._augment(image, mask)
        if self.normalization == "scene":
            if scene_id not in self.scene_stats:
                raise KeyError(f"No per-scene normalization statistics for scene {scene_id}")
            mean, std = self.scene_stats[scene_id]
        else:
            mean, std = self.mean, self.std
        image = (image - mean) / std
        image = self._augment_normalized(image)
        image = torch.from_numpy(np.ascontiguousarray(image)).float()
        mask = torch.from_numpy(np.ascontiguousarray(mask)).long()
        metadata = {
            "sample_id": str(row["sample_id"]),
            "scene_id": scene_id,
            "reserve_id": str(row.get("reserve_id", "")),
        }
        return image, mask, metadata


def read_manifest(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"scene_id": str, "reserve_id": str})
    missing = REQUIRED_MANIFEST_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    return frame


def remap_manifest_anchor_classes(frame: pd.DataFrame, data_config: dict) -> pd.DataFrame:
    """Map reusable raw anchor classes into the current model taxonomy."""
    result = frame.copy()
    anchor_remap_config = data_config.get("anchor_class_remap", {})
    anchor_remap = {int(source): int(target) for source, target in anchor_remap_config.items()}
    result["raw_anchor_class"] = result["anchor_class"].astype(int)
    result["anchor_class"] = result["raw_anchor_class"].map(
        lambda value: anchor_remap.get(int(value), int(value))
    )
    if bool(data_config.get("drop_ignored_anchor_samples", True)):
        result = result[result["anchor_class"] != 255].copy()
    result["anchor_class"] = result["anchor_class"].astype(int)
    return result


def validate_scene_files(frame: pd.DataFrame, config: dict) -> None:
    root = Path(config["root"])
    image_template = config.get("image_template", "images/scene_{scene_id}_image.tif")
    label_template = config.get("label_template", "labels/scene_{scene_id}_label.tif")
    missing = []
    for scene_id in sorted(frame["scene_id"].astype(str).unique()):
        image_path = root / image_template.format(scene_id=scene_id)
        label_path = root / label_template.format(scene_id=scene_id)
        if not image_path.exists() or not label_path.exists():
            missing.append((scene_id, image_path.exists(), label_path.exists()))
    if missing:
        details = ", ".join(f"{sid}(image={img},label={lab})" for sid, img, lab in missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"Processed scene files are incomplete: {details}{suffix}. Wait for --mode prepare to finish."
        )


def _worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def build_dataloaders(config: dict) -> tuple[DataLoader, DataLoader, pd.DataFrame]:
    data_config = config["data"]
    manifest_path = Path(data_config.get("manifest", Path(data_config["root"]) / "manifests" / "samples.csv"))
    frame = read_manifest(manifest_path)
    # Base manifests retain the canonical 8-class label taxonomy. For a
    # particular experiment, mirror the pixel label remap on anchor classes so
    # balancing and validation-tile selection operate on the model taxonomy.
    # Samples anchored on a class mapped to ignore are dropped without editing
    # the reusable base CSV.
    # Keep this explicit instead of assuming ``label_remap``: older derived
    # manifests may already contain model-space anchor values.
    frame = remap_manifest_anchor_classes(frame, data_config)
    train_frame = frame[frame["split"] == "train"].copy()
    val_frame = frame[frame["split"] == "val"].copy()
    if train_frame.empty or val_frame.empty:
        raise ValueError(f"Manifest needs non-empty train and val splits: train={len(train_frame)}, val={len(val_frame)}")
    validate_scene_files(pd.concat([train_frame, val_frame]), data_config)

    train_dataset = RasterWindowDataset(train_frame, data_config, augment=True)
    val_dataset = RasterWindowDataset(val_frame, data_config, augment=False)
    loader_config = config.get("loader", {})
    workers = int(loader_config.get("num_workers", 4))
    batch_size = int(loader_config.get("batch_size", 4))
    val_batch_size = int(loader_config.get("val_batch_size", batch_size))

    sampler = None
    shuffle = True
    if loader_config.get("balanced_sampling", True):
        power = float(loader_config.get("sampler_power", 0.5))
        counts = train_frame["anchor_class"].value_counts().to_dict()
        raw = train_frame["anchor_class"].map(
            lambda value: 1.0 / max(counts[int(value)], 1) ** power
        ).to_numpy(dtype=np.float64)
        scene_power = float(loader_config.get("scene_sampler_power", 0.0))
        if scene_power > 0:
            smoothing = float(loader_config.get("scene_sampler_smoothing", 50.0))
            scene_counts = train_frame["scene_id"].astype(str).value_counts().to_dict()
            scene_factor = train_frame["scene_id"].astype(str).map(
                lambda value: 1.0 / (scene_counts[value] + smoothing) ** scene_power
            ).to_numpy(dtype=np.float64)
            raw *= scene_factor
        raw /= raw.mean()
        max_weight = float(loader_config.get("max_sampler_weight", 0.0))
        if max_weight > 0:
            raw = np.clip(raw, 1.0 / max_weight, max_weight)
        weights = torch.as_tensor(raw, dtype=torch.double)
        samples_per_epoch = int(loader_config.get("samples_per_epoch", len(train_frame)))
        if samples_per_epoch <= 0:
            raise ValueError("loader.samples_per_epoch must be positive")
        sampler = WeightedRandomSampler(weights, num_samples=samples_per_epoch, replacement=True)
        shuffle = False

    common = {
        "num_workers": workers,
        "pin_memory": bool(loader_config.get("pin_memory", True)),
        "persistent_workers": workers > 0,
        "worker_init_fn": _worker_seed,
    }
    if workers > 0:
        common["prefetch_factor"] = int(loader_config.get("prefetch_factor", 2))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        drop_last=bool(loader_config.get("drop_last", True)),
        **common,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        drop_last=False,
        **common,
    )
    return train_loader, val_loader, frame
