#!/usr/bin/env python
"""Create a small, strictly scene-separated validation split.

All windows from a scene remain in one split.  Validation scenes must also
contain complete scene-reserve connected groups, preventing the same reserve
from appearing in both train and validation through overlapping imagery.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_VAL_SCENES = [
    "13361690001",  # GF1
    "13383996001",  # GF1
    "13866969001",  # GF2
    "14061581001",  # GF2
    "1420448460",   # GF6
    "1420452426",   # GF6
]

IGNORED_ANCHOR_CLASSES = {2, 7, 8}


def count_dict(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().sort_index().items()}


def split_summary(frame: pd.DataFrame, scenes: pd.DataFrame) -> dict:
    effective = frame[~frame["anchor_class"].astype(int).isin(IGNORED_ANCHOR_CLASSES)].copy()
    scene_split = frame[["scene_id", "split"]].drop_duplicates()
    scene_split = scene_split.merge(scenes[["scene_id", "sensor"]], on="scene_id", how="left")
    return {
        "raw_rows": count_dict(frame["split"]),
        "effective_3class_rows": count_dict(effective["split"]),
        "scenes": count_dict(scene_split["split"]),
        "sensors_by_split": {
            split: count_dict(group["sensor"])
            for split, group in scene_split.groupby("split", sort=True)
        },
        "effective_anchor_counts": {
            split: count_dict(group["anchor_class"].astype(int))
            for split, group in effective.groupby("split", sort=True)
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="data/dataset_multisensor/manifests/samples.csv",
        help="Canonical manifest containing every sampled scene",
    )
    parser.add_argument(
        "--scene-metadata",
        default="data/dataset_multisensor/sources/scenes_selected.csv",
    )
    parser.add_argument(
        "--scene-reserve-links",
        default="data/dataset_multisensor/manifests/scene_reserve_links.csv",
    )
    parser.add_argument(
        "--output",
        default="data/dataset_multisensor/manifests/samples_scene_holdout_6val.csv",
    )
    parser.add_argument("--val-scenes", nargs="+", default=DEFAULT_VAL_SCENES)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = Path(args.input)
    output = Path(args.output)
    val_scenes = {str(value) for value in args.val_scenes}

    frame = pd.read_csv(
        source,
        encoding="utf-8-sig",
        dtype={"scene_id": str, "reserve_id": str, "anchor_feature_id": str},
    )
    scenes = pd.read_csv(args.scene_metadata, encoding="utf-8-sig", dtype={"scene_id": str})
    links = pd.read_csv(
        args.scene_reserve_links,
        encoding="utf-8-sig",
        dtype={"scene_id": str, "reserve_id": str, "group_id": str},
    )

    available = set(frame["scene_id"].astype(str))
    missing = sorted(val_scenes - available)
    if missing:
        raise ValueError(f"Validation scenes are absent from the manifest: {missing}")

    # Every connected group touched by validation must be entirely held out.
    scene_groups = links[["scene_id", "group_id"]].drop_duplicates()
    selected_groups = set(scene_groups.loc[scene_groups["scene_id"].isin(val_scenes), "group_id"])
    group_scenes = set(scene_groups.loc[scene_groups["group_id"].isin(selected_groups), "scene_id"])
    # Source preparation can retain a footprint with no accepted sample windows.
    # Such a scene is absent from this manifest and cannot leak into either split.
    group_scenes &= available
    partial = sorted(group_scenes - val_scenes)
    if partial:
        raise ValueError(
            "Validation selection splits a scene-reserve connected group. "
            f"Add these scenes to validation or choose other groups: {partial}"
        )

    if "source_split" not in frame.columns:
        frame.insert(frame.columns.get_loc("split") + 1, "source_split", frame["split"].astype(str))
    frame["split"] = frame["scene_id"].isin(val_scenes).map({True: "val", False: "train"})

    scene_leakage = frame.groupby("scene_id")["split"].nunique()
    reserve_leakage = frame.groupby("reserve_id")["split"].nunique()
    if (scene_leakage > 1).any() or (reserve_leakage > 1).any():
        raise RuntimeError("Scene or reserve leakage detected after split assignment")

    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")

    validation_details = (
        scenes.loc[scenes["scene_id"].isin(val_scenes), ["scene_id", "sensor", "source_path"]]
        .sort_values(["sensor", "scene_id"])
        .to_dict(orient="records")
    )
    report = {
        "source_manifest": str(source),
        "output_manifest": str(output),
        "policy": "strict scene holdout with complete scene-reserve connected groups",
        "ignored_anchor_classes_for_3class_training": sorted(IGNORED_ANCHOR_CLASSES),
        "validation_scenes": validation_details,
        "validation_connected_groups": sorted(selected_groups),
        "scene_leakage_count": int((scene_leakage > 1).sum()),
        "reserve_leakage_count": int((reserve_leakage > 1).sum()),
        **split_summary(frame, scenes),
    }
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
