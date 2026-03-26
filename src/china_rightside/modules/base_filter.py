from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from china_rightside.config import FilterConfig


@dataclass(slots=True)
class BaseFilter:
    config: FilterConfig

    def apply(
        self,
        snapshot: pd.DataFrame,
        st_flags: pd.DataFrame,
        history_map: Dict[str, pd.DataFrame],
        financial_health: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if snapshot.empty:
            return pd.DataFrame()

        data = snapshot.copy()
        data["code"] = data["code"].astype(str)

        st_codes = set(st_flags.get("code", pd.Series(dtype=str)).astype(str).tolist())
        data["is_st"] = data["code"].isin(st_codes)

        avg_amount_20d = {}
        for code, hist in history_map.items():
            if hist is None or hist.empty:
                avg_amount_20d[code] = np.nan
                continue
            avg_amount_20d[code] = float(hist["amount"].tail(20).mean()) if "amount" in hist.columns else np.nan
        data["avg_amount_20d"] = data["code"].map(avg_amount_20d)

        if "latest_price" not in data.columns and "close" in data.columns:
            data["latest_price"] = data["close"]

        data["filter_reason"] = ""

        conditions = {
            "is_st": data["is_st"],
            "low_liquidity": data["avg_amount_20d"] < self.config.min_avg_amount_20d,
            "low_price": data["latest_price"] < self.config.min_latest_price,
            "small_mv": data["total_mv"] < self.config.min_total_mv,
            "abnormal_60d_move": data["pct_60d"].abs() > self.config.max_abs_pct_60d,
        }

        reason_cols = []
        for reason, cond in conditions.items():
            col = f"flag_{reason}"
            data[col] = cond.fillna(False)
            reason_cols.append(col)

        if financial_health is not None and not financial_health.empty:
            bad_financial_codes = set(
                financial_health.loc[financial_health["is_financial_abnormal"] == True, "code"].astype(str).tolist()
            )
            data["flag_financial_abnormal"] = data["code"].isin(bad_financial_codes)
            reason_cols.append("flag_financial_abnormal")

        data["is_filtered_out"] = data[reason_cols].any(axis=1)
        data["passed_base_filter"] = ~data["is_filtered_out"]

        def collect_reasons(row: pd.Series) -> str:
            reasons = [c.replace("flag_", "") for c in reason_cols if bool(row[c])]
            return ",".join(reasons)

        data["filter_reason"] = data.apply(collect_reasons, axis=1)
        return data.loc[data["passed_base_filter"]].copy()
