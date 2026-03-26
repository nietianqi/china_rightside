from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from typing import Any, Callable

import pandas as pd

from china_rightside.config import PipelineConfig
from china_rightside.utils.cache import FileCache
from china_rightside.utils.normalizer import normalize_dataframe
from china_rightside.utils.retry import execute_with_retry, run_with_timeout

logger = logging.getLogger(__name__)


class AkshareDataLoader:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.cache = FileCache(
            cache_dir=config.cache.cache_dir,
            ttl_minutes=config.cache.ttl_minutes,
            enabled=config.cache.enabled,
        )

        try:
            import akshare as ak  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("akshare is required. Install dependencies first.") from exc

        self.ak = ak

    def _cache_key(self, api_name: str, kwargs: dict[str, Any]) -> str:
        payload = {
            "api": api_name,
            "kwargs": kwargs,
            "today": datetime.now().strftime("%Y%m%d"),
            "loader": asdict(self.config.loader),
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _run_api(self, api_name: str, api_func: Callable[..., pd.DataFrame], **kwargs: Any) -> pd.DataFrame:
        key = self._cache_key(api_name, kwargs)
        cached = self.cache.get(key)
        if cached is not None:
            return cached.copy()

        def invoke() -> pd.DataFrame:
            return run_with_timeout(
                lambda: api_func(**kwargs),
                timeout_seconds=self.config.loader.timeout_seconds,
            )

        result = execute_with_retry(
            invoke,
            retry_times=self.config.loader.retry_times,
            retry_delay_seconds=self.config.loader.retry_delay_seconds,
        )
        normalized = normalize_dataframe(result)
        self.cache.set(key, normalized)
        logger.info("Fetched %s rows=%s", api_name, len(normalized))
        return normalized.copy()

    def load_stock_snapshot(self) -> pd.DataFrame:
        return self._run_api("stock_zh_a_spot_em", self.ak.stock_zh_a_spot_em)

    def load_stock_history(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
        period: str = "daily",
    ) -> pd.DataFrame:
        out = self._run_api(
            "stock_zh_a_hist",
            self.ak.stock_zh_a_hist,
            symbol=str(symbol),
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
            period=period,
        )
        if "date" in out.columns:
            out["date"] = pd.to_datetime(out["date"])
        out["code"] = str(symbol)
        out["adjust_type"] = adjust
        return out

    def load_st_flags(self) -> pd.DataFrame:
        out = self._run_api("stock_zh_a_st_em", self.ak.stock_zh_a_st_em)
        out["is_st"] = True
        return out

    def load_individual_info(self, symbol: str) -> pd.DataFrame:
        out = self._run_api(
            "stock_individual_info_em",
            self.ak.stock_individual_info_em,
            symbol=str(symbol),
        )
        out["code"] = str(symbol)
        return out

    def load_earnings_report(self, date: str) -> pd.DataFrame:
        return self._run_api("stock_yjbb_em", self.ak.stock_yjbb_em, date=date)

    def load_earnings_fast_report(self, date: str) -> pd.DataFrame:
        return self._run_api("stock_yjkb_em", self.ak.stock_yjkb_em, date=date)

    def load_earnings_forecast(self, date: str) -> pd.DataFrame:
        return self._run_api("stock_yjyg_em", self.ak.stock_yjyg_em, date=date)

    def load_balance_sheet(self, date: str) -> pd.DataFrame:
        return self._run_api("stock_zcfz_em", self.ak.stock_zcfz_em, date=date)

    def load_income_statement(self, date: str) -> pd.DataFrame:
        return self._run_api("stock_lrb_em", self.ak.stock_lrb_em, date=date)

    def load_cashflow_statement(self, date: str) -> pd.DataFrame:
        return self._run_api("stock_xjll_em", self.ak.stock_xjll_em, date=date)

    def load_financial_indicator(self, symbol: str, start_year: str = "2020") -> pd.DataFrame:
        out = self._run_api(
            "stock_financial_analysis_indicator",
            self.ak.stock_financial_analysis_indicator,
            symbol=str(symbol),
            start_year=start_year,
        )
        out["code"] = str(symbol)
        return out

    def load_industry_boards(self) -> pd.DataFrame:
        return self._run_api("stock_board_industry_name_em", self.ak.stock_board_industry_name_em)

    def load_industry_members(self, symbol: str) -> pd.DataFrame:
        out = self._run_api(
            "stock_board_industry_cons_em",
            self.ak.stock_board_industry_cons_em,
            symbol=symbol,
        )
        out["board_name"] = symbol
        return out

    def load_industry_history(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        period: str = "\u65e5k",
        adjust: str = "",
    ) -> pd.DataFrame:
        out = self._run_api(
            "stock_board_industry_hist_em",
            self.ak.stock_board_industry_hist_em,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            period=period,
            adjust=adjust,
        )
        if "date" in out.columns:
            out["date"] = pd.to_datetime(out["date"])
        out["board_name"] = symbol
        return out

    def load_hsgt_hold_stock(
        self,
        market: str = "\u5317\u5411",
        indicator: str = "\u4eca\u65e5\u6392\u884c",
    ) -> pd.DataFrame:
        return self._run_api(
            "stock_hsgt_hold_stock_em",
            self.ak.stock_hsgt_hold_stock_em,
            market=market,
            indicator=indicator,
        )

    def load_hsgt_board_rank(
        self,
        symbol: str = "\u5317\u5411\u8d44\u91d1\u589e\u6301\u884c\u4e1a\u677f\u5757\u6392\u884c",
        indicator: str = "\u4eca\u65e5",
    ) -> pd.DataFrame:
        return self._run_api(
            "stock_hsgt_board_rank_em",
            self.ak.stock_hsgt_board_rank_em,
            symbol=symbol,
            indicator=indicator,
        )

    @staticmethod
    def derive_default_report_date(run_end_date: str | None = None) -> str:
        if run_end_date:
            dt = datetime.strptime(run_end_date, "%Y%m%d")
        else:
            dt = datetime.now()
        if dt.month <= 4:
            return f"{dt.year - 1}1231"
        if dt.month <= 8:
            return f"{dt.year}0331"
        if dt.month <= 10:
            return f"{dt.year}0630"
        return f"{dt.year}0930"
