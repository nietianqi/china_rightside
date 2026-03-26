from __future__ import annotations

import re
from typing import Dict

import numpy as np
import pandas as pd


COMMON_COLUMN_MAP: Dict[str, str] = {
    "\u4ee3\u7801": "code",
    "\u540d\u79f0": "name",
    "\u6700\u65b0\u4ef7": "latest_price",
    "\u6536\u76d8": "close",
    "\u5f00\u76d8": "open",
    "\u6700\u9ad8": "high",
    "\u6700\u4f4e": "low",
    "\u65e5\u671f": "date",
    "\u65f6\u95f4": "time",
    "\u6210\u4ea4\u91cf": "volume",
    "\u6210\u4ea4\u989d": "amount",
    "\u632f\u5e45": "amplitude",
    "\u6da8\u8dcc\u5e45": "pct_chg",
    "\u6da8\u8dcc\u989d": "chg_amount",
    "\u6362\u624b\u7387": "turnover_rate",
    "\u91cf\u6bd4": "volume_ratio",
    "\u5e02\u76c8\u7387-\u52a8\u6001": "pe_dynamic",
    "\u5e02\u76c8\u7387": "pe",
    "\u5e02\u51c0\u7387": "pb",
    "\u603b\u5e02\u503c": "total_mv",
    "\u6d41\u901a\u5e02\u503c": "circ_mv",
    "60\u65e5\u6da8\u8dcc\u5e45": "pct_60d",
    "\u5e74\u521d\u81f3\u4eca\u6da8\u8dcc\u5e45": "pct_ytd",
    "\u677f\u5757\u540d\u79f0": "board_name",
    "\u677f\u5757\u4ee3\u7801": "board_code",
    "\u4e0a\u6da8\u5bb6\u6570": "rising_count",
    "\u4e0b\u8dcc\u5bb6\u6570": "falling_count",
    "\u9886\u6da8\u80a1\u7968": "leader_stock",
    "\u9886\u6da8\u80a1": "leader_stock",
    "\u6240\u5c5e\u884c\u4e1a": "industry",
    "\u6240\u5904\u884c\u4e1a": "industry",
    "\u884c\u4e1a": "industry",
    "\u516c\u544a\u65e5\u671f": "announce_date",
    "\u603b\u80a1\u672c": "total_share",
    "\u6bcf\u80a1\u51c0\u8d44\u4ea7": "bps",
    "\u80a1\u606f\u7387": "dividend_yield",
    "\u80a1\u606f\u7387TTM": "dividend_yield_ttm",
    "\u80a1\u606f\u7387(TTM)": "dividend_yield_ttm",
    "\u5e02\u76c8\u7387(TTM)": "pe_ttm",
    "\u6bcf\u80a1\u6536\u76ca": "eps",
    "\u6263\u975e\u6bcf\u80a1\u6536\u76ca": "adjusted_eps",
    "\u6bcf\u80a1\u7ecf\u8425\u73b0\u91d1\u6d41\u91cf": "operating_cf_per_share",
    "\u6bcf\u80a1\u7ecf\u8425\u73b0\u91d1\u6d41": "operating_cf_per_share",
    "\u8425\u4e1a\u603b\u6536\u5165": "revenue",
    "\u8425\u4e1a\u603b\u6536\u5165\u540c\u6bd4": "revenue_yoy",
    "\u51c0\u5229\u6da6": "net_profit",
    "\u51c0\u5229\u6da6\u540c\u6bd4": "net_profit_yoy",
    "\u51c0\u8d44\u4ea7\u6536\u76ca\u7387": "roe",
    "\u8d44\u4ea7\u62a5\u916c\u7387": "roa",
    "\u51c0\u8d44\u4ea7\u62a5\u916c\u7387": "roe",
    "\u9500\u552e\u6bdb\u5229\u7387": "gross_margin",
    "\u9500\u552e\u51c0\u5229\u7387": "net_margin",
    "\u8425\u4e1a\u5229\u6da6\u7387": "operating_margin",
    "\u8d44\u4ea7\u8d1f\u503a\u7387": "asset_liability_ratio",
    "\u8d27\u5e01\u8d44\u91d1": "cash",
    "\u5e94\u6536\u8d26\u6b3e": "accounts_receivable",
    "\u5b58\u8d27": "inventory",
    "\u603b\u8d44\u4ea7": "total_assets",
    "\u603b\u8d1f\u503a": "total_liabilities",
    "\u80a1\u4e1c\u6743\u76ca\u5408\u8ba1": "total_equity",
    "\u7ecf\u8425\u6027\u73b0\u91d1\u6d41\u51c0\u989d": "operating_cf",
    "\u6295\u8d44\u6027\u73b0\u91d1\u6d41\u51c0\u989d": "investing_cf",
    "\u878d\u8d44\u6027\u73b0\u91d1\u6d41\u51c0\u989d": "financing_cf",
    "\u51c0\u73b0\u91d1\u6d41": "net_cf",
    "\u9884\u6d4b\u6307\u6807": "forecast_item",
    "\u4e1a\u7ee9\u53d8\u52a8": "performance_change",
    "\u9884\u544a\u7c7b\u578b": "forecast_type",
    "\u4e1a\u7ee9\u53d8\u52a8\u5e45\u5ea6": "performance_change_ratio",
    "\u6392\u540d": "rank",
    "\u4eca\u65e5\u589e\u6301\u4f30\u8ba1-\u5e02\u503c": "today_estimated_net_add_mv",
    "\u4eca\u65e5\u589e\u6301\u4f30\u8ba1-\u5360\u677f\u5757\u6bd4": "today_estimated_net_add_ratio",
    "\u589e\u6301\u4f30\u8ba1\u5e02\u503c": "net_add_mv",
    "\u6301\u80a1\u5e02\u503c\u53d8\u5316": "hold_mv_change",
    "\u6301\u80a1\u5e02\u503c": "hold_mv",
    "\u6301\u80a1\u6570\u91cf": "hold_volume",
}

NON_NUMERIC_COLUMNS = {
    "code",
    "name",
    "board_name",
    "board_code",
    "industry",
    "leader_stock",
    "announce_date",
    "date",
    "time",
    "forecast_item",
    "performance_change",
    "forecast_type",
}


def _snake_case(value: str) -> str:
    value = value.strip().replace("(", "_").replace(")", "")
    value = value.replace("-", "_").replace("/", "_")
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^0-9a-zA-Z_\u4e00-\u9fa5]", "", value)
    value = re.sub(r"_+", "_", value)
    return value.lower().strip("_")


def _parse_number(v: object) -> object:
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)

    s = str(v).strip()
    if s in {"", "-", "--", "nan", "None", "null"}:
        return np.nan

    multiplier = 1.0
    if s.endswith("%"):
        s = s[:-1]
        multiplier = 0.01
    elif s.endswith("\u4ebf"):
        s = s[:-1]
        multiplier = 1e8
    elif s.endswith("\u4e07"):
        s = s[:-1]
        multiplier = 1e4

    s = s.replace(",", "")
    try:
        return float(s) * multiplier
    except ValueError:
        return v


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    renamed = {}
    for c in df.columns:
        normalized = COMMON_COLUMN_MAP.get(c, _snake_case(str(c)))
        renamed[c] = normalized

    out = df.rename(columns=renamed).copy()
    for col in out.columns:
        if col in NON_NUMERIC_COLUMNS:
            continue
        parsed = out[col].map(_parse_number)
        numeric = pd.to_numeric(parsed, errors="coerce")
        ratio = float(numeric.notna().mean()) if len(numeric) else 0.0
        if ratio >= 0.7:
            out[col] = numeric
        else:
            out[col] = parsed

    return out
