#!/usr/bin/env python
"""Create a deterministic, scene-capped training manifest.

Validation and test rows are preserved verbatim. Only oversized training
scenes are downsampled, stratified by anchor class. Very small class strata are
kept in full so scene capping does not remove rare labels by accident.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


def stable_seed(base_seed: int, scene_id: str, anchor_class: int) -> int:
    payload = f"{base_seed}:{scene_id}:{anchor_class}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def allocate_counts(
    counts: pd.Series,
    cap: int,
    keep_small_strata: int,
    preserve_anchor_classes: set[int],
) -> dict[int, int]:
    counts = counts.sort_index().astype(int)
    allocation = {int(key): 0 for key in counts.index}

    preserved = counts[
        (counts <= keep_small_strata) | counts.index.to_series().astype(int).isin(preserve_anchor_classes)
    ]
    for key, value in preserved.items():
        allocation[int(key)] = int(value)

    remaining = cap - sum(allocation.values())
    large = counts[~counts.index.isin(preserved.index)]
    if remaining <= 0 or large.empty:
        return allocation

    desired = large / large.sum() * remaining
    base = desired.astype(int)
    for key, value in base.items():
        allocation[int(key)] = min(int(value), int(counts.loc[key]))

    leftover = cap - sum(allocation.values())
    fractional = (desired - base).sort_values(ascending=False)
    while leftover > 0:
        changed = False
        for key in fractional.index:
            key = int(key)
            if allocation[key] < int(counts.loc[key]):
                allocation[key] += 1
                leftover -= 1
                changed = True
                if leftover == 0:
                    break
        if not changed:
            break
    return allocation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/dataset/manifests/samples.csv")
    parser.add_argument("--output", default="data/dataset/manifests/samples_scene_cap700.csv")
    parser.add_argument("--max-train-windows-per-scene", type=int, default=700)
    parser.add_argument("--keep-small-strata", type=int, default=32)
    parser.add_argument(
        "--preserve-anchor-classes",
        type=int,
        nargs="*",
        default=[],
        help="Anchor classes retained in full when a training scene is capped",
    )
    parser.add_argument(
        "--drop-anchor-classes",
        type=int,
        nargs="*",
        default=[],
        help="Remove windows anchored on these source classes before scene capping",
    )
    parser.add_argument(
        "--anchor-class-map",
        nargs="*",
        default=[],
        metavar="SOURCE:TARGET",
        help="Remap retained anchor classes, for example 3:2 4:3",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.max_train_windows_per_scene <= 0:
        raise ValueError("--max-train-windows-per-scene must be positive")

    input_path = Path(args.input)
    output_path = Path(args.output)
    frame = pd.read_csv(input_path, encoding="utf-8-sig", dtype={"scene_id": str, "reserve_id": str})
    if args.drop_anchor_classes:
        frame = frame[~frame["anchor_class"].astype(int).isin(args.drop_anchor_classes)].copy()
    anchor_class_map: dict[int, int] = {}
    for item in args.anchor_class_map:
        source, separator, target = item.partition(":")
        if not separator:
            raise ValueError(f"Invalid --anchor-class-map value: {item!r}")
        anchor_class_map[int(source)] = int(target)
    if anchor_class_map:
        original_anchor = frame["anchor_class"].astype(int)
        frame["anchor_class"] = original_anchor.map(lambda value: anchor_class_map.get(value, value))
    train = frame[frame["split"] == "train"].copy()
    untouched = frame[frame["split"] != "train"].copy()

    selected_parts: list[pd.DataFrame] = []
    for scene_id, scene in train.groupby("scene_id", sort=True):
        if len(scene) <= args.max_train_windows_per_scene:
            selected_parts.append(scene)
            continue

        allocation = allocate_counts(
            scene["anchor_class"].value_counts(),
            args.max_train_windows_per_scene,
            args.keep_small_strata,
            set(args.preserve_anchor_classes),
        )
        for anchor_class, group in scene.groupby("anchor_class", sort=True):
            count = allocation[int(anchor_class)]
            if count <= 0:
                continue
            if count >= len(group):
                selected_parts.append(group)
            else:
                selected_parts.append(
                    group.sample(
                        n=count,
                        replace=False,
                        random_state=stable_seed(args.seed, str(scene_id), int(anchor_class)),
                    )
                )

    selected_train = pd.concat(selected_parts, ignore_index=False)
    result = pd.concat([selected_train, untouched], ignore_index=False).sort_index().reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"input rows:  {len(frame)}")
    print(f"output rows: {len(result)}")
    print(f"train rows:  {len(train)} -> {len(selected_train)}")
    print("train rows by scene:")
    print(selected_train["scene_id"].value_counts().to_string())
    print("train rows by anchor class:")
    print(selected_train["anchor_class"].value_counts().sort_index().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
