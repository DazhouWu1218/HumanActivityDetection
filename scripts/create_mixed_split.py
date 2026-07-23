#!/usr/bin/env python
"""Create a scene-mixed train/validation manifest without rebuilding rasters.

The canonical ``samples.csv`` uses strict scene/reserve holdouts.  This utility
creates a second, deliberately easier development split in which every scene
can contribute to both train and validation.  Windows derived from the same
positive anchor feature are kept together.  Background windows are grouped by
a coarse spatial block so nearby background samples are not split individually.

This split is useful for training on the full imagery domain and judging visual
quality.  Its validation metrics must not be reported as unseen-scene results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "sample_id",
    "scene_id",
    "reserve_id",
    "split",
    "row_off",
    "col_off",
    "height",
    "width",
    "sample_source",
    "anchor_feature_id",
    "anchor_class",
}


def stable_rank(seed: int, value: str) -> int:
    payload = f"{seed}:{value}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def build_group_keys(frame: pd.DataFrame, background_block_size: int) -> pd.Series:
    positive = frame["sample_source"].eq("positive_anchor") & frame["anchor_feature_id"].notna()
    keys = pd.Series(index=frame.index, dtype="object")
    keys.loc[positive] = (
        "feature:"
        + frame.loc[positive, "scene_id"].astype(str)
        + ":"
        + frame.loc[positive, "anchor_feature_id"].astype(str)
    )

    background = ~positive
    center_row = frame.loc[background, "row_off"].astype(int) + frame.loc[background, "height"].astype(int) // 2
    center_col = frame.loc[background, "col_off"].astype(int) + frame.loc[background, "width"].astype(int) // 2
    block_row = center_row // background_block_size
    block_col = center_col // background_block_size
    keys.loc[background] = (
        "background:"
        + frame.loc[background, "scene_id"].astype(str)
        + ":"
        + frame.loc[background, "reserve_id"].fillna("").astype(str)
        + ":"
        + block_row.astype(str)
        + ":"
        + block_col.astype(str)
    )
    return keys


def ensure_effective_scene_coverage(
    frame: pd.DataFrame, assignments: pd.Series, ignored_anchor_classes: set[int], seed: int
) -> pd.Series:
    """Make every feasible scene occur in both splits after model class filtering."""
    result = assignments.copy()
    effective = frame[~frame["anchor_class"].astype(int).isin(ignored_anchor_classes)]
    for scene_id, scene_rows in effective.groupby("scene_id", sort=True):
        groups = scene_rows["mixed_group"].astype(str).unique().tolist()
        if len(groups) < 2:
            continue
        present = set(result.loc[scene_rows.index])
        if "val" not in present:
            candidates = sorted(groups, key=lambda value: (stable_rank(seed + 101, value), value))
            chosen = candidates[0]
            result.loc[frame["mixed_group"].astype(str).eq(chosen)] = "val"
        elif "train" not in present:
            candidates = sorted(groups, key=lambda value: (stable_rank(seed + 202, value), value))
            chosen = candidates[0]
            result.loc[frame["mixed_group"].astype(str).eq(chosen)] = "train"
    return result


def assign_mixed_splits(
    frame: pd.DataFrame, val_fraction: float, seed: int, ignored_anchor_classes: set[int]
) -> pd.Series:
    group_table = (
        frame.groupby("mixed_group", as_index=False)
        .agg(scene_id=("scene_id", "first"), anchor_class=("anchor_class", "first"), samples=("sample_id", "size"))
    )
    assignments: dict[str, str] = {}
    for (_, _), stratum in group_table.groupby(["scene_id", "anchor_class"], sort=True, dropna=False):
        ordered = stratum.assign(
            rank=stratum["mixed_group"].map(lambda value: stable_rank(seed, str(value)))
        ).sort_values(["rank", "mixed_group"])
        groups = ordered["mixed_group"].astype(str).tolist()
        if len(groups) < 2:
            assignments[groups[0]] = "train"
            continue

        sizes = ordered["samples"].astype(int).tolist()
        target = sum(sizes) * val_fraction
        cumulative = 0
        best_k = 1
        best_error = float("inf")
        # Leave at least one group from every scene/class stratum in train.
        for k, size in enumerate(sizes[:-1], 1):
            cumulative += size
            error = abs(cumulative - target)
            if error < best_error:
                best_error = error
                best_k = k
        for index, group in enumerate(groups):
            assignments[group] = "val" if index < best_k else "train"

    result = frame["mixed_group"].astype(str).map(assignments)
    if result.isna().any():
        raise RuntimeError("Some mixed groups were not assigned")
    return ensure_effective_scene_coverage(frame, result, ignored_anchor_classes, seed)


def build_report(
    frame: pd.DataFrame,
    source: Path,
    output: Path,
    val_fraction: float,
    block_size: int,
    ignored_anchor_classes: set[int],
) -> dict:
    group_leakage = frame.groupby("mixed_group")["split"].nunique()
    feature_rows = frame[frame["sample_source"].eq("positive_anchor") & frame["anchor_feature_id"].notna()]
    feature_leakage = feature_rows.groupby(["scene_id", "anchor_feature_id"])["split"].nunique()
    scene_matrix = frame.groupby(["scene_id", "split"]).size().unstack(fill_value=0)
    effective = frame[~frame["anchor_class"].astype(int).isin(ignored_anchor_classes)].copy()
    effective_scene_matrix = effective.groupby(["scene_id", "split"]).size().unstack(fill_value=0)
    return {
        "source_manifest": str(source),
        "output_manifest": str(output),
        "policy": "scene/class-stratified feature groups; coarse spatial groups for background",
        "warning": "Mixed validation is not an unseen-scene benchmark.",
        "val_fraction_requested": val_fraction,
        "background_block_size": block_size,
        "ignored_anchor_classes": sorted(ignored_anchor_classes),
        "rows": {key: int(value) for key, value in frame["split"].value_counts().sort_index().items()},
        "groups": int(frame["mixed_group"].nunique()),
        "group_leakage_count": int((group_leakage > 1).sum()),
        "positive_feature_leakage_count": int((feature_leakage > 1).sum()),
        "scenes": {
            split: int(frame.loc[frame["split"].eq(split), "scene_id"].nunique()) for split in ("train", "val")
        },
        "effective_3class_rows": {
            key: int(value) for key, value in effective["split"].value_counts().sort_index().items()
        },
        "effective_3class_scenes": {
            split: int(effective.loc[effective["split"].eq(split), "scene_id"].nunique())
            for split in ("train", "val")
        },
        "scenes_missing_a_raw_split": scene_matrix[(scene_matrix == 0).any(axis=1)].index.astype(str).tolist(),
        "scenes_missing_an_effective_split": effective_scene_matrix[
            (effective_scene_matrix == 0).any(axis=1)
        ].index.astype(str).tolist(),
        "raw_anchor_counts": {
            split: {str(int(code)): int(count) for code, count in group["anchor_class"].value_counts().sort_index().items()}
            for split, group in frame.groupby("split")
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="data/dataset_multisensor/manifests/samples.csv",
        help="Canonical strict-split manifest",
    )
    parser.add_argument(
        "--output",
        default="data/dataset_multisensor/manifests/samples_mixed.csv",
        help="Output mixed manifest",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--background-block-size", type=int, default=2048)
    parser.add_argument(
        "--ignored-anchor-classes",
        type=int,
        nargs="*",
        default=[2, 7, 8],
        help="Raw anchor classes dropped by the model configuration",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.05 <= args.val_fraction <= 0.40:
        raise ValueError("--val-fraction must be in [0.05, 0.40]")
    if args.background_block_size < 512:
        raise ValueError("--background-block-size must be at least 512 pixels")

    source = Path(args.input)
    output = Path(args.output)
    frame = pd.read_csv(
        source,
        encoding="utf-8-sig",
        dtype={"scene_id": str, "reserve_id": str, "anchor_feature_id": str},
    )
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    frame.insert(frame.columns.get_loc("split") + 1, "source_split", frame["split"].astype(str))
    frame["mixed_group"] = build_group_keys(frame, args.background_block_size)
    frame["split"] = assign_mixed_splits(
        frame, args.val_fraction, args.seed, set(args.ignored_anchor_classes)
    )
    if frame.groupby("mixed_group")["split"].nunique().max() != 1:
        raise RuntimeError("Mixed group leakage detected")

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    report = build_report(
        frame,
        source,
        output,
        args.val_fraction,
        args.background_block_size,
        set(args.ignored_anchor_classes),
    )
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
