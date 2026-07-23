from __future__ import annotations

import json
from pathlib import Path

import yaml

from .full_inference import run_full_boundary_inference


def _site_images(site: dict) -> list[Path]:
    explicit = site.get("images")
    if explicit:
        paths = [Path(value) for value in explicit]
    else:
        image_dir = Path(site["image_dir"])
        paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".tif", ".tiff"})
    if not paths:
        raise FileNotFoundError(f"No TIFF imagery configured for site {site.get('name', '<unnamed>')}")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing site imagery: {missing}")
    return paths


def run_extra_validation_sites(
    checkpoint_path: str | Path,
    sites_config_path: str | Path,
    output_root: str | Path,
    patch_size: int = 512,
    stride: int = 384,
    batch_size: int = 16,
    max_overview_dimension: int = 2200,
    device_name: str = "auto",
    continue_on_error: bool = False,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    sites_config_path = Path(sites_config_path)
    output_root = Path(output_root)
    payload = yaml.safe_load(sites_config_path.read_text(encoding="utf-8")) or {}
    sites = payload.get("sites", [])
    if not sites:
        raise ValueError(f"No sites configured in {sites_config_path}")
    output_root.mkdir(parents=True, exist_ok=True)

    results = []
    for site in sites:
        name = str(site["name"])
        boundary = Path(site["boundary"])
        try:
            if not boundary.exists():
                raise FileNotFoundError(boundary)
            summary = run_full_boundary_inference(
                checkpoint_path=checkpoint_path,
                image_paths=_site_images(site),
                boundary_path=boundary,
                output_dir=output_root / name,
                patch_size=patch_size,
                stride=stride,
                batch_size=batch_size,
                max_overview_dimension=max_overview_dimension,
                device_name=device_name,
            )
            results.append({"name": name, "status": "ok", "output_dir": str(output_root / name), "summary": summary})
        except Exception as error:
            results.append({"name": name, "status": "error", "error": f"{type(error).__name__}: {error}"})
            if not continue_on_error:
                raise

    aggregate = {
        "checkpoint": str(checkpoint_path),
        "sites_config": str(sites_config_path),
        "site_count": len(sites),
        "successful_sites": sum(result["status"] == "ok" for result in results),
        "failed_sites": sum(result["status"] == "error" for result in results),
        "results": results,
    }
    (output_root / "extra_validation_summary.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return aggregate
