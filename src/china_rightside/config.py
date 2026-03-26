from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass(slots=True)
class CacheConfig:
    cache_dir: str = "cache"
    ttl_minutes: int = 240
    enabled: bool = True


@dataclass(slots=True)
class LoaderConfig:
    retry_times: int = 3
    retry_delay_seconds: float = 1.5
    timeout_seconds: int = 300


@dataclass(slots=True)
class RunConfig:
    start_date: str = "20220101"
    end_date: str = ""
    adjust: str = "qfq"
    history_window: int = 300
    max_symbols: int = 300


@dataclass(slots=True)
class FilterConfig:
    min_avg_amount_20d: float = 1e8
    min_latest_price: float = 3.0
    min_total_mv: float = 3e9
    max_abs_pct_60d: float = 120.0


@dataclass(slots=True)
class TechnicalConfig:
    low_quantile_120_max: float = 0.45
    low_quantile_250_max: float = 0.5
    sideways_window: int = 12
    sideways_amplitude_max: float = 0.18
    washout_days: int = 8
    launch_days: int = 3
    launch_pct_min: float = 0.05
    volume_ratio_min: float = 1.25


@dataclass(slots=True)
class FundamentalConfig:
    roe_min: float = 0.05
    gross_margin_min: float = 0.12
    net_margin_min: float = 0.03
    asset_liability_ratio_max: float = 0.75
    ocf_to_profit_min: float = 0.8


@dataclass(slots=True)
class ValuationConfig:
    target_dividend_yield: float = 0.035
    bear_discount: float = 0.15
    bull_premium: float = 0.15
    default_pe: float = 20.0
    default_pb: float = 2.0


@dataclass(slots=True)
class WeightsConfig:
    technical_score: float = 0.5
    fundamental_score: float = 0.2
    valuation_score: float = 0.15
    catalyst_score: float = 0.15


@dataclass(slots=True)
class ExportConfig:
    output_dir: str = "outputs"
    basename_prefix: str = "china_rightside"
    formats: List[str] = field(default_factory=lambda: ["csv", "excel", "json"])


@dataclass(slots=True)
class PipelineConfig:
    cache: CacheConfig = field(default_factory=CacheConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    run: RunConfig = field(default_factory=RunConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    technical: TechnicalConfig = field(default_factory=TechnicalConfig)
    fundamental: FundamentalConfig = field(default_factory=FundamentalConfig)
    valuation: ValuationConfig = field(default_factory=ValuationConfig)
    weights: WeightsConfig = field(default_factory=WeightsConfig)
    export: ExportConfig = field(default_factory=ExportConfig)


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _merge_dict(base[key], value)
        else:
            base[key] = value
    return base


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_config(config_path: str | None = None) -> PipelineConfig:
    project_root = Path(__file__).resolve().parents[2]
    default_path = project_root / "config" / "default_config.json"

    base = _read_json(default_path)
    if config_path:
        override = _read_json(Path(config_path))
        base = _merge_dict(base, override)

    return PipelineConfig(
        cache=CacheConfig(**base.get("cache", {})),
        loader=LoaderConfig(**base.get("loader", {})),
        run=RunConfig(**base.get("run", {})),
        filter=FilterConfig(**base.get("filter", {})),
        technical=TechnicalConfig(**base.get("technical", {})),
        fundamental=FundamentalConfig(**base.get("fundamental", {})),
        valuation=ValuationConfig(**base.get("valuation", {})),
        weights=WeightsConfig(**base.get("weights", {})),
        export=ExportConfig(**base.get("export", {})),
    )
