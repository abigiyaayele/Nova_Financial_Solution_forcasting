"""Load the YAML settings and resolve the project's folders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    """Settings plus the folder that relative paths start from."""

    root: Path
    settings: dict[str, Any]

    def __getitem__(self, section: str) -> dict[str, Any]:
        return self.settings[section]

    @property
    def data_dir(self) -> Path:
        return self.root / self["data"]["dir"]

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    """Read a config file. Folders are resolved from the parent of `configs/`."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"No config file at {path}. Run from the repository folder.")
    settings = yaml.safe_load(path.read_text())
    missing = {"data", "universe", "sentiment", "forecast", "risk", "backtest"} - set(settings)
    if missing:
        raise ValueError(f"{path.name} is missing these sections: {sorted(missing)}")
    return Config(root=path.parent.parent, settings=settings)
