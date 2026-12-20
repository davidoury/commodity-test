"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import yaml


@dataclass(frozen=True)
class CommoditySpec:
    symbol: str
    name: str
    sector: str
    zip_file: str
    quote_unit: str
    point_multiplier: float


@dataclass(frozen=True)
class Phase1Config:
    start_date: str
    end_date: str
    roll_trigger: str
    adjustment_method: str
    return_type: str
    min_oi_threshold: int
    rolling_vol_window: int


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    raw_data_dir: Path
    processed_data_dir: Path
    output_dir: Path
    phase1: Phase1Config
    universe: Dict[str, CommoditySpec]


def load_config(config_path: str | Path = "config.yaml") -> ProjectConfig:
    """Load and validate project configuration from YAML."""
    path = Path(config_path).resolve()
    root_dir = path.parent

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    proj = raw["project"]
    p1 = raw["phase1"]
    universe = {
        sym: CommoditySpec(symbol=sym, **spec)
        for sym, spec in raw["universe"].items()
    }

    return ProjectConfig(
        name=proj["name"],
        raw_data_dir=(root_dir / proj["raw_data_dir"]).resolve(),
        processed_data_dir=(root_dir / proj["processed_data_dir"]).resolve(),
        output_dir=(root_dir / proj["output_dir"]).resolve(),
        phase1=Phase1Config(
            start_date=p1["start_date"],
            end_date=p1["end_date"],
            roll_trigger=p1["roll_trigger"],
            adjustment_method=p1["adjustment_method"],
            return_type=p1["return_type"],
            min_oi_threshold=int(p1.get("min_oi_threshold", 0)),
            rolling_vol_window=int(p1.get("rolling_vol_window", 63)),
        ),
        universe=universe,
    )
