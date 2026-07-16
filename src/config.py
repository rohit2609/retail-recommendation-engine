from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AppConfig:
    raw: dict[str, Any]
    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / self.raw["paths"]["data_dir"]

    @property
    def models_dir(self) -> Path:
        return self.root / self.raw["paths"]["models_dir"]

    @property
    def outputs_dir(self) -> Path:
        return self.root / self.raw["paths"]["outputs_dir"]

    @property
    def random_state(self) -> int:
        return int(self.raw.get("project", {}).get("random_state", 42))


def load_config(path: str | Path = "configs/config.yaml") -> AppConfig:
    config_path = Path(path)
    resolved = config_path.resolve()
    root = resolved.parent.parent if resolved.parent.name == "configs" else Path.cwd()
    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    for key in ["paths", "schema", "preprocessing", "models"]:
        raw.setdefault(key, {})
    raw["paths"].setdefault("data_dir", "data")
    raw["paths"].setdefault("models_dir", "models")
    raw["paths"].setdefault("outputs_dir", "outputs")
    return AppConfig(raw=raw, root=root)
