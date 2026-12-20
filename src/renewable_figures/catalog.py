"""Dataset path catalog with gitignored local path overrides."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _resolve_root(base_dir: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


class Catalog:
    """Resolve dataset keys from config/datasets.yaml plus optional local overrides.

    If ``config/paths.local.yaml`` exists beside the main config (or a path is
    given via ``RENEWABLE_PATHS_CONFIG``), any keys under its ``roots`` mapping
    override the generic defaults in ``datasets.yaml`` without requiring tracked
    files to hold machine-specific paths.
    """

    def __init__(
        self,
        config: Path | str = ROOT / "config/datasets.yaml",
        local_config: Path | str | None = None,
    ):
        config = Path(config).resolve()
        settings = yaml.safe_load(config.read_text())
        self.roots = {
            key: _resolve_root(config.parent, value)
            for key, value in settings["roots"].items()
        }

        # Overlay machine-specific paths when available (only when using the default
        # config directory or an explicitly supplied local_config / env override).
        override_path: Path | None = None
        if local_config is not None:
            override_path = Path(local_config).resolve()
        elif os.environ.get("RENEWABLE_PATHS_CONFIG"):
            override_path = Path(os.environ["RENEWABLE_PATHS_CONFIG"]).resolve()
        else:
            candidate = config.parent / "paths.local.yaml"
            if candidate.exists():
                override_path = candidate

        if override_path is not None and override_path.exists():
            override = yaml.safe_load(override_path.read_text()) or {}
            for key, value in (override.get("roots") or {}).items():
                self.roots[key] = _resolve_root(override_path.parent, value)

        self.datasets = settings["datasets"]
        self.provenance = settings.get("provenance", {})

    def path(self, key: str, **parameters) -> Path:
        root, template = self.datasets[key]
        return self.roots[root] / template.format(**parameters)

    def open(self, key: str, **kwargs):
        path = self.path(key)
        if path.suffix == ".zarr":
            return xr.open_zarr(path, consolidated=True, **kwargs)
        return xr.open_dataset(path, **kwargs)

    def table(self, key: str) -> pd.DataFrame:
        path = self.path(key)
        return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
