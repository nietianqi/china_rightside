from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class CatalystScorer:
    def score_symbol(
        self,
        code: str,
        yjyg_row: pd.Series | None,
        yjkb_row: pd.Series | None,
        northbound_row: pd.Series | None,
        board_rank_value: float | None,
        industry_momentum: float | None,
    ) -> dict[str, Any]:
        reasons = []
        risks = []

        earnings_boost = 0.35
        if yjyg_row is not None and not yjyg_row.empty:
            change = self._extract(yjyg_row, ["performance_change_ratio", "performance_change"])
            change = change / 100 if change > 1 else change
            if change > 0:
                earnings_boost = 0.7 + min(change, 1.0) * 0.2
                reasons.append("positive_earnings_forecast")
            elif change < -0.1:
                earnings_boost = 0.15
                risks.append("negative_earnings_forecast")

        if yjkb_row is not None and not yjkb_row.empty:
            profit_yoy = self._extract(yjkb_row, ["net_profit_yoy"]) 
            profit_yoy = profit_yoy / 100 if profit_yoy > 1 else profit_yoy
            if profit_yoy > 0.1:
                earnings_boost = max(earnings_boost, 0.75)
                reasons.append("earnings_fast_report_growth")
            elif profit_yoy < -0.1:
                earnings_boost = min(earnings_boost, 0.25)
                risks.append("earnings_fast_report_decline")

        northbound_score = 0.4
        if northbound_row is not None and not northbound_row.empty:
            rank_score = self._extract(northbound_row, ["rank"])
            if rank_score > 0 and rank_score <= 50:
                northbound_score = 0.85
                reasons.append("northbound_top_rank")
            else:
                hold_change = self._extract(
                    northbound_row,
                    ["hold_mv_change", "net_add_mv", "today_estimated_net_add_mv"],
                )
                if hold_change > 0:
                    northbound_score = 0.68
                    reasons.append("northbound_net_buy")

        board_score = 0.4
        if board_rank_value is not None and not np.isnan(board_rank_value):
            board_score = float(np.clip(0.5 + board_rank_value / 0.2, 0.0, 1.0))
            if board_score > 0.65:
                reasons.append("board_rank_improving")

        momentum_score = 0.4
        if industry_momentum is not None and not np.isnan(industry_momentum):
            momentum_score = float(np.clip(0.5 + industry_momentum / 0.2, 0.0, 1.0))
            if momentum_score > 0.65:
                reasons.append("industry_momentum_up")

        total = earnings_boost * 0.35 + northbound_score * 0.3 + board_score * 0.2 + momentum_score * 0.15
        catalyst_score = float(np.clip(total * 100, 0, 100))

        if catalyst_score < 35:
            risks.append("weak_catalyst")

        return {
            "code": code,
            "catalyst_score": catalyst_score,
            "catalyst_reasons": reasons,
            "catalyst_risks": risks,
        }

    @staticmethod
    def _extract(row: pd.Series, columns: list[str]) -> float:
        for c in columns:
            if c in row.index:
                v = pd.to_numeric(pd.Series([row[c]]), errors="coerce").iloc[0]
                if np.isfinite(v):
                    return float(v)
        return float("nan")
