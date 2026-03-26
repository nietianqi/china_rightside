from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from china_rightside.config import TechnicalConfig


@dataclass(slots=True)
class TechnicalScanner:
    config: TechnicalConfig

    def _safe_ratio(self, numerator: float, denominator: float) -> float:
        if denominator == 0 or np.isnan(denominator):
            return 0.0
        return numerator / denominator

    def score_symbol(
        self,
        code: str,
        hist: pd.DataFrame,
        snapshot_row: pd.Series,
        industry_strength: float = 0.0,
        northbound_boost: float = 0.0,
    ) -> dict[str, Any]:
        if hist is None or hist.empty or len(hist) < 60:
            return {
                "code": code,
                "technical_score": 0.0,
                "technical_reasons": ["history_insufficient"],
                "technical_risks": ["insufficient_history"],
            }

        hist = hist.sort_values("date") if "date" in hist.columns else hist.copy()
        close = pd.to_numeric(hist["close"], errors="coerce").dropna()
        volume = pd.to_numeric(hist.get("volume", pd.Series(dtype=float)), errors="coerce")

        if len(close) < 60:
            return {
                "code": code,
                "technical_score": 0.0,
                "technical_reasons": ["history_insufficient"],
                "technical_risks": ["insufficient_history"],
            }

        latest = float(close.iloc[-1])

        win120 = close.tail(120)
        win250 = close.tail(250)
        p120 = self._safe_ratio(latest - float(win120.min()), float(win120.max() - win120.min()))
        p250 = self._safe_ratio(latest - float(win250.min()), float(win250.max() - win250.min())) if len(win250) >= 100 else p120
        low_score = 1.0 - min(1.0, (p120 / max(self.config.low_quantile_120_max, 1e-6) + p250 / max(self.config.low_quantile_250_max, 1e-6)) / 2)

        sideways = close.tail(self.config.sideways_window)
        sideways_amplitude = self._safe_ratio(float(sideways.max() - sideways.min()), float(sideways.mean()))
        sideways_score = 1.0 if sideways_amplitude <= self.config.sideways_amplitude_max else max(0.0, 1 - sideways_amplitude)

        wash_window = close.tail(self.config.washout_days + self.config.sideways_window)
        pre = wash_window.head(self.config.sideways_window)
        post = wash_window.tail(self.config.washout_days)
        pre_low = float(pre.min()) if len(pre) else latest
        post_low = float(post.min()) if len(post) else latest
        recovered = latest >= pre_low
        washout_score = 1.0 if (post_low < pre_low and recovered) else 0.4 if recovered else 0.0

        launch_days = min(self.config.launch_days, len(close) - 1)
        launch_return = self._safe_ratio(float(close.iloc[-1] - close.iloc[-launch_days - 1]), float(close.iloc[-launch_days - 1]))
        vol_recent = float(volume.tail(launch_days).mean()) if len(volume) else 0.0
        vol_base = float(volume.tail(20 + launch_days).head(20).mean()) if len(volume) > 25 else vol_recent
        vol_ratio = self._safe_ratio(vol_recent, vol_base)
        launch_ok = launch_return >= self.config.launch_pct_min and vol_ratio >= self.config.volume_ratio_min
        launch_score = 1.0 if launch_ok else max(0.0, launch_return / max(self.config.launch_pct_min, 1e-6)) * 0.7

        industry_score = np.clip(industry_strength, -0.1, 0.15) + 0.1
        industry_score = float(np.clip(industry_score / 0.25, 0.0, 1.0))
        northbound_score = float(np.clip(northbound_boost, 0.0, 1.0))

        weighted = (
            low_score * 0.26
            + sideways_score * 0.18
            + washout_score * 0.16
            + launch_score * 0.26
            + industry_score * 0.08
            + northbound_score * 0.06
        )
        technical_score = float(np.clip(weighted * 100, 0, 100))

        reasons = []
        risks = []
        if p120 <= self.config.low_quantile_120_max:
            reasons.append("price_in_low_quantile_120d")
        if p250 <= self.config.low_quantile_250_max:
            reasons.append("price_in_low_quantile_250d")
        if sideways_amplitude <= self.config.sideways_amplitude_max:
            reasons.append("sideways_compression")
        if washout_score >= 0.8:
            reasons.append("secondary_washout_and_recovery")
        if launch_ok:
            reasons.append("three_day_launch_with_volume")
        if industry_score >= 0.6:
            reasons.append("industry_resonance")
        if northbound_score >= 0.6:
            reasons.append("northbound_resonance")

        if launch_return < 0:
            risks.append("recent_momentum_negative")
        if vol_ratio < 1.0:
            risks.append("volume_not_expanding")
        if p120 > 0.8:
            risks.append("not_low_position")

        return {
            "code": code,
            "technical_score": technical_score,
            "technical_reasons": reasons,
            "technical_risks": risks,
            "launch_return": launch_return,
            "volume_ratio": vol_ratio,
            "low_position_120": p120,
            "low_position_250": p250,
        }
