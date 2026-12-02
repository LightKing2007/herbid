"""Configuration loaders and Track A / Track B data compliance guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_json_config(name: str, config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    path = config_dir / name
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_datasets_config(config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    return load_json_config("datasets.json", config_dir)["datasets"]


def load_thresholds_config(config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    return load_json_config("thresholds.json", config_dir)


def load_traits_vocab(config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    return load_json_config("traits_vocab.json", config_dir)


def load_core40_herbs(config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    return load_json_config("core40_herbs.json", config_dir)


def assert_dataset_allowed(dataset_name: str, track: str = "A", config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    """Enforce Track A (academic) vs Track B (hospital/commercial) dataset compliance."""
    datasets = load_datasets_config(config_dir)
    if dataset_name not in datasets:
        raise KeyError(f"Unknown dataset: {dataset_name!r}")
    meta = datasets[dataset_name]
    normalized_track = track.strip().upper()
    if normalized_track not in {"A", "B"}:
        raise ValueError(f"track must be 'A' or 'B', got {track!r}")
    if normalized_track == "B" and not meta.get("commercial_allowed", False):
        raise PermissionError(
            f"Dataset {dataset_name!r} is forbidden in Track B (hospital/commercial): "
            f"{meta.get('license_note', 'non-commercial license')}"
        )
    return meta
