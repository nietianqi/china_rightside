from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from china_rightside.config import WeightsConfig


@dataclass(slots=True)
class TotalRanker:
    config: WeightsConfig

    def rank(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        out = df.copy()
        out["total_score"] = (
            out["technical_score"].fillna(0) * self.config.technical_score
            + out["fundamental_score"].fillna(0) * self.config.fundamental_score
            + out["valuation_score"].fillna(0) * self.config.valuation_score
            + out["catalyst_score"].fillna(0) * self.config.catalyst_score
        )

        out["selected_reasons"] = out.apply(self._build_reasons, axis=1)
        out["risk_flags"] = out.apply(self._build_risks, axis=1)

        columns = [
            "code",
            "name",
            "industry",
            "latest_price",
            "technical_score",
            "fundamental_score",
            "valuation_score",
            "catalyst_score",
            "total_score",
            "fair_value_bear",
            "fair_value_base",
            "fair_value_bull",
            "fair_value_mid",
            "upside_to_mid",
            "selected_reasons",
            "risk_flags",
            "valuation_reason",
            "valuation_confidence",
        ]

        ordered = out[[c for c in columns if c in out.columns]].sort_values("total_score", ascending=False)
        return ordered.reset_index(drop=True)

    @staticmethod
    def _normalize_list(value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(v) for v in value if str(v)]
        if isinstance(value, str) and value:
            return [value]
        return []

    def _build_reasons(self, row: pd.Series) -> str:
        reasons = []
        reasons.extend(self._normalize_list(row.get("technical_reasons")))
        reasons.extend(self._normalize_list(row.get("fundamental_reasons")))
        reasons.extend(self._normalize_list(row.get("valuation_reason")))
        reasons.extend(self._normalize_list(row.get("catalyst_reasons")))
        dedup = list(dict.fromkeys(reasons))
        return ";".join(dedup)

    def _build_risks(self, row: pd.Series) -> str:
        risks = []
        risks.extend(self._normalize_list(row.get("technical_risks")))
        risks.extend(self._normalize_list(row.get("fundamental_risks")))
        risks.extend(self._normalize_list(row.get("valuation_risks")))
        risks.extend(self._normalize_list(row.get("catalyst_risks")))
        dedup = list(dict.fromkeys(risks))
        return ";".join(dedup)
