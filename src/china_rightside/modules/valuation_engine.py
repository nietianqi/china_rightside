from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from china_rightside.config import ValuationConfig


@dataclass(slots=True)
class ValuationEngine:
    config: ValuationConfig

    def score_symbol(
        self,
        code: str,
        snapshot_row: pd.Series,
        hist: pd.DataFrame,
        financial_result: dict[str, Any] | None,
        individual_info: pd.DataFrame | None,
        industry_pe_median: float | None = None,
        industry_pb_median: float | None = None,
    ) -> dict[str, Any]:
        price = self._pick(snapshot_row, ["latest_price", "close"])
        pe = self._pick(snapshot_row, ["pe_dynamic", "pe_ttm", "pe"])
        pb = self._pick(snapshot_row, ["pb"])

        eps = self._pick_dict(financial_result, ["eps", "adjusted_eps"])
        bps = self._pick_dict(financial_result, ["bps"])
        roe = self._pick_dict(financial_result, ["roe"])

        if np.isnan(eps) and price > 0 and pe > 0:
            eps = price / pe

        if (np.isnan(bps) or bps <= 0) and price > 0 and pb > 0:
            bps = price / pb

        if np.isnan(pe) and price > 0 and eps > 0:
            pe = price / eps
        if np.isnan(pb) and price > 0 and bps > 0:
            pb = price / bps

        pe_target = industry_pe_median if industry_pe_median and industry_pe_median > 0 else self.config.default_pe
        pb_target = industry_pb_median if industry_pb_median and industry_pb_median > 0 else self.config.default_pb

        fair_values = []
        reasons = []

        if eps > 0:
            pe_fair = eps * pe_target
            fair_values.append(pe_fair)
            reasons.append("pe_percentile_valuation")

        if bps > 0:
            pb_fair = bps * pb_target
            fair_values.append(pb_fair)
            reasons.append("pb_percentile_valuation")

        justified_pb = np.nan
        if roe > 0:
            justified_pb = min(max(roe / 0.12, 0.8), 3.5)
            if bps > 0:
                fair_values.append(bps * justified_pb)
                reasons.append("roe_adjusted_book_valuation")

        div_yield = self._extract_info_value(individual_info, ["dividend_yield_ttm", "dividend_yield"])
        if div_yield > 0 and price > 0:
            if div_yield > 1:
                div_yield = div_yield / 100
            div_fair = price * div_yield / self.config.target_dividend_yield
            fair_values.append(div_fair)
            reasons.append("dividend_yield_reverse_valuation")

        if hist is not None and not hist.empty and "close" in hist.columns:
            close = pd.to_numeric(hist["close"], errors="coerce").dropna()
            if len(close) >= 120:
                percentile = (close <= price).mean()
                if percentile < 0.4:
                    fair_values.append(price * (1 + (0.4 - percentile)))
                    reasons.append("price_percentile_reversion")

        fair_values = [v for v in fair_values if np.isfinite(v) and v > 0]
        if not fair_values:
            fair_mid = price
            confidence = 0.2
        else:
            fair_mid = float(np.mean(fair_values))
            confidence = min(1.0, 0.25 + len(fair_values) * 0.18)

        fair_bear = fair_mid * (1 - self.config.bear_discount)
        fair_bull = fair_mid * (1 + self.config.bull_premium)
        upside = (fair_mid - price) / price if price > 0 else 0.0

        valuation_score = float(np.clip(50 + upside * 180 + (confidence - 0.5) * 20, 0, 100))

        risk_flags = []
        if pe > pe_target * 1.4:
            risk_flags.append("pe_overstretched")
        if pb > pb_target * 1.4:
            risk_flags.append("pb_overstretched")
        if upside < 0:
            risk_flags.append("price_above_fair_mid")

        return {
            "code": code,
            "valuation_score": valuation_score,
            "fair_value_bear": float(fair_bear),
            "fair_value_base": float(fair_mid),
            "fair_value_bull": float(fair_bull),
            "fair_value_mid": float(fair_mid),
            "upside_to_mid": float(upside),
            "valuation_confidence": float(confidence),
            "valuation_reason": reasons,
            "valuation_risks": risk_flags,
            "justified_pb": float(justified_pb) if np.isfinite(justified_pb) else np.nan,
            "pe_used": float(pe) if np.isfinite(pe) else np.nan,
            "pb_used": float(pb) if np.isfinite(pb) else np.nan,
        }

    @staticmethod
    def _pick(row: pd.Series, columns: list[str]) -> float:
        for c in columns:
            if c in row.index:
                v = pd.to_numeric(pd.Series([row[c]]), errors="coerce").iloc[0]
                if np.isfinite(v):
                    return float(v)
        return float("nan")

    @staticmethod
    def _pick_dict(data: dict[str, Any] | None, columns: list[str]) -> float:
        if data is None:
            return float("nan")
        for c in columns:
            if c in data:
                v = pd.to_numeric(pd.Series([data[c]]), errors="coerce").iloc[0]
                if np.isfinite(v):
                    return float(v)
        return float("nan")

    @staticmethod
    def _extract_info_value(df: pd.DataFrame | None, columns: list[str]) -> float:
        if df is None or df.empty:
            return float("nan")
        for c in columns:
            if c in df.columns:
                value = pd.to_numeric(df[c], errors="coerce").dropna()
                if not value.empty:
                    return float(value.iloc[0])
        return float("nan")
