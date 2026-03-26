from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from china_rightside.config import FundamentalConfig


def _latest_row(df: pd.DataFrame | None) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=object)
    if "date" in df.columns:
        ordered = df.sort_values("date")
        return ordered.iloc[-1]
    return df.iloc[-1]


@dataclass(slots=True)
class FundamentalScorer:
    config: FundamentalConfig

    def score_symbol(
        self,
        code: str,
        financial_indicator: pd.DataFrame | None,
        earnings_row: pd.Series | None = None,
        income_row: pd.Series | None = None,
        cashflow_row: pd.Series | None = None,
        balance_row: pd.Series | None = None,
    ) -> dict[str, Any]:
        ind = _latest_row(financial_indicator)
        earnings = earnings_row if earnings_row is not None else pd.Series(dtype=object)
        income = income_row if income_row is not None else pd.Series(dtype=object)
        cash = cashflow_row if cashflow_row is not None else pd.Series(dtype=object)
        balance = balance_row if balance_row is not None else pd.Series(dtype=object)

        roe = self._pick(ind, ["roe"])
        gross_margin = self._pick(ind, ["gross_margin"])
        net_margin = self._pick(ind, ["net_margin"])
        eps = self._pick(ind, ["eps", "adjusted_eps"])
        adjusted_eps = self._pick(ind, ["adjusted_eps"])
        bps = self._pick(ind, ["bps"])
        operating_cf_per_share = self._pick(ind, ["operating_cf_per_share"])

        roe = roe / 100 if roe > 1 else roe
        gross_margin = gross_margin / 100 if gross_margin > 1 else gross_margin
        net_margin = net_margin / 100 if net_margin > 1 else net_margin

        revenue_yoy = self._pick(earnings, ["revenue_yoy"])
        profit_yoy = self._pick(earnings, ["net_profit_yoy"])
        if np.isnan(revenue_yoy):
            revenue_yoy = self._pick(income, ["revenue_yoy"])
        if np.isnan(profit_yoy):
            profit_yoy = self._pick(income, ["net_profit_yoy"])
        revenue_yoy = revenue_yoy / 100 if revenue_yoy > 1 else revenue_yoy
        profit_yoy = profit_yoy / 100 if profit_yoy > 1 else profit_yoy

        operating_cf = self._pick(cash, ["operating_cf"])
        net_profit = self._pick(income, ["net_profit"])
        if np.isnan(net_profit):
            net_profit = self._pick(earnings, ["net_profit"])
        ocf_ratio = operating_cf / net_profit if (not np.isnan(net_profit) and net_profit != 0) else np.nan

        asset_liability_ratio = self._pick(balance, ["asset_liability_ratio"])
        asset_liability_ratio = asset_liability_ratio / 100 if asset_liability_ratio > 1 else asset_liability_ratio

        profitability = self._to_score(roe, self.config.roe_min, 0.2)
        margin = (
            self._to_score(gross_margin, self.config.gross_margin_min, 0.5)
            + self._to_score(net_margin, self.config.net_margin_min, 0.2)
        ) / 2
        growth = (
            self._to_score(revenue_yoy, 0.0, 0.6)
            + self._to_score(profit_yoy, 0.0, 0.6)
        ) / 2
        cash_quality = self._to_score(ocf_ratio, self.config.ocf_to_profit_min, 1.6)
        leverage = 1.0 - self._to_score(asset_liability_ratio, self.config.asset_liability_ratio_max, 1.0)
        leverage = float(np.clip(leverage, 0, 1))

        weighted = (
            profitability * 0.25
            + margin * 0.2
            + growth * 0.2
            + cash_quality * 0.2
            + leverage * 0.15
        )
        score = float(np.clip(weighted * 100, 0, 100))

        reasons = []
        risks = []
        if roe >= self.config.roe_min:
            reasons.append("roe_above_threshold")
        if gross_margin >= self.config.gross_margin_min:
            reasons.append("gross_margin_healthy")
        if profit_yoy > 0:
            reasons.append("profit_recovering")
        if cash_quality >= 0.9:
            reasons.append("cashflow_matches_profit")

        if roe < 0:
            risks.append("negative_roe")
        if profit_yoy < -0.2:
            risks.append("profit_decline")
        if asset_liability_ratio > self.config.asset_liability_ratio_max:
            risks.append("high_leverage")
        if not np.isnan(ocf_ratio) and ocf_ratio < self.config.ocf_to_profit_min:
            risks.append("weak_operating_cashflow")

        return {
            "code": code,
            "fundamental_score": score,
            "fundamental_reasons": reasons,
            "fundamental_risks": risks,
            "is_financial_abnormal": len(risks) >= 2,
            "roe": roe,
            "eps": eps,
            "adjusted_eps": adjusted_eps,
            "bps": bps,
            "operating_cf_per_share": operating_cf_per_share,
            "gross_margin": gross_margin,
            "net_margin": net_margin,
            "revenue_yoy": revenue_yoy,
            "profit_yoy": profit_yoy,
            "asset_liability_ratio": asset_liability_ratio,
            "ocf_to_profit": ocf_ratio,
        }

    @staticmethod
    def _pick(row: pd.Series, cols: list[str]) -> float:
        for c in cols:
            if c in row.index:
                v = pd.to_numeric(pd.Series([row[c]]), errors="coerce").iloc[0]
                if not np.isnan(v):
                    return float(v)
        return float("nan")

    @staticmethod
    def _to_score(value: float, base: float, full: float) -> float:
        if np.isnan(value):
            return 0.35
        if value <= base:
            return float(np.clip((value / base) * 0.6 if base != 0 else 0.5, 0, 0.6))
        if value >= full:
            return 1.0
        return float(np.clip((value - base) / (full - base), 0, 1))
