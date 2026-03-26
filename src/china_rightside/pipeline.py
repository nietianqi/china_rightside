from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from china_rightside.config import PipelineConfig
from china_rightside.modules.base_filter import BaseFilter
from china_rightside.modules.catalyst_scorer import CatalystScorer
from china_rightside.modules.data_loader import AkshareDataLoader
from china_rightside.modules.fundamental_scorer import FundamentalScorer
from china_rightside.modules.report_generator import ReportGenerator
from china_rightside.modules.technical_scanner import TechnicalScanner
from china_rightside.modules.total_ranker import TotalRanker
from china_rightside.modules.valuation_engine import ValuationEngine

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineResult:
    ranked: pd.DataFrame
    exported_paths: dict[str, str]
    tables: dict[str, pd.DataFrame]


class ChinaRightSidePipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.loader = AkshareDataLoader(config)
        self.base_filter = BaseFilter(config.filter)
        self.technical = TechnicalScanner(config.technical)
        self.fundamental = FundamentalScorer(config.fundamental)
        self.valuation = ValuationEngine(config.valuation)
        self.catalyst = CatalystScorer()
        self.ranker = TotalRanker(config.weights)
        self.reporter = ReportGenerator(config.export)

    def run(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        max_symbols: int | None = None,
        adjust: str | None = None,
        export: bool = True,
    ) -> PipelineResult:
        run_cfg = self.config.run
        start_date = start_date or run_cfg.start_date
        end_date = end_date or run_cfg.end_date or datetime.now().strftime("%Y%m%d")
        max_symbols = max_symbols or run_cfg.max_symbols
        adjust = adjust or run_cfg.adjust

        snapshot = self.loader.load_stock_snapshot()
        if snapshot.empty:
            raise RuntimeError("stock snapshot is empty")

        snapshot = snapshot.sort_values("amount", ascending=False).head(max_symbols).copy()
        snapshot["code"] = snapshot["code"].astype(str)

        st_flags = self.loader.load_st_flags()
        st_flags["code"] = st_flags.get("code", pd.Series(dtype=str)).astype(str)

        history_map = self._load_histories(snapshot["code"].tolist(), start_date, end_date, adjust)

        industry_board = self.loader.load_industry_boards()
        industry_members, industry_hist = self._load_industry_context(
            industry_board=industry_board,
            start_date=start_date,
            end_date=end_date,
            max_boards=12,
        )

        report_date = self.loader.derive_default_report_date(end_date)
        earnings_report = self.loader.load_earnings_report(report_date)
        earnings_fast_report = self.loader.load_earnings_fast_report(report_date)
        earnings_forecast = self.loader.load_earnings_forecast(report_date)
        balance_sheet = self.loader.load_balance_sheet(report_date)
        income_statement = self.loader.load_income_statement(report_date)
        cashflow_statement = self.loader.load_cashflow_statement(report_date)

        for table in [
            earnings_report,
            earnings_fast_report,
            earnings_forecast,
            balance_sheet,
            income_statement,
            cashflow_statement,
        ]:
            table["code"] = table.get("code", pd.Series(dtype=str)).astype(str)

        financial_indicator_map: dict[str, pd.DataFrame] = {}
        financial_health_rows = []
        for code in snapshot["code"].tolist():
            indicator = self._safe_load_financial_indicator(code)
            financial_indicator_map[code] = indicator

            health = self.fundamental.score_symbol(
                code=code,
                financial_indicator=indicator,
                earnings_row=self._row_by_code(earnings_report, code),
                income_row=self._row_by_code(income_statement, code),
                cashflow_row=self._row_by_code(cashflow_statement, code),
                balance_row=self._row_by_code(balance_sheet, code),
            )
            financial_health_rows.append(
                {
                    "code": code,
                    "is_financial_abnormal": health["is_financial_abnormal"],
                }
            )

        filtered = self.base_filter.apply(
            snapshot=snapshot,
            st_flags=st_flags,
            history_map=history_map,
            financial_health=pd.DataFrame(financial_health_rows),
        )

        northbound_stock = self._safe_load_hsgt_hold_stock(
            market="\u5317\u5411",
            indicator="\u4eca\u65e5\u6392\u884c",
        )
        northbound_board = self._safe_load_hsgt_board_rank(
            symbol="\u5317\u5411\u8d44\u91d1\u589e\u6301\u884c\u4e1a\u677f\u5757\u6392\u884c",
            indicator="\u4eca\u65e5",
        )

        northbound_stock["code"] = northbound_stock.get("code", pd.Series(dtype=str)).astype(str)

        industry_map = self._build_industry_map(filtered, earnings_report, industry_members)
        industry_strength_map = self._build_industry_strength_map(industry_board)
        board_rank_map = self._build_board_rank_map(northbound_board)

        records: list[dict[str, Any]] = []
        for _, row in filtered.iterrows():
            code = str(row["code"])
            hist = history_map.get(code, pd.DataFrame())
            industry = industry_map.get(code, "unknown")
            industry_strength = industry_strength_map.get(industry, self._industry_hist_momentum(industry_hist, industry))
            board_rank_value = board_rank_map.get(industry)

            north_row = self._row_by_code(northbound_stock, code)
            north_boost = 0.8 if north_row is not None and not north_row.empty else 0.2

            technical_result = self.technical.score_symbol(
                code=code,
                hist=hist,
                snapshot_row=row,
                industry_strength=industry_strength,
                northbound_boost=north_boost,
            )

            fundamental_result = self.fundamental.score_symbol(
                code=code,
                financial_indicator=financial_indicator_map.get(code),
                earnings_row=self._row_by_code(earnings_report, code),
                income_row=self._row_by_code(income_statement, code),
                cashflow_row=self._row_by_code(cashflow_statement, code),
                balance_row=self._row_by_code(balance_sheet, code),
            )

            valuation_result = self.valuation.score_symbol(
                code=code,
                snapshot_row=row,
                hist=hist,
                financial_result=fundamental_result,
                individual_info=self._safe_load_individual_info(code),
                industry_pe_median=self._industry_median(filtered, industry_map, industry, "pe_dynamic"),
                industry_pb_median=self._industry_median(filtered, industry_map, industry, "pb"),
            )

            catalyst_result = self.catalyst.score_symbol(
                code=code,
                yjyg_row=self._row_by_code(earnings_forecast, code),
                yjkb_row=self._row_by_code(earnings_fast_report, code),
                northbound_row=north_row,
                board_rank_value=board_rank_value,
                industry_momentum=industry_strength,
            )

            merged = {
                "code": code,
                "name": row.get("name", ""),
                "industry": industry,
                "latest_price": row.get("latest_price", row.get("close", 0.0)),
            }
            merged.update(technical_result)
            merged.update(fundamental_result)
            merged.update(valuation_result)
            merged.update(catalyst_result)
            records.append(merged)

        scored_df = pd.DataFrame(records)
        ranked_df = self.ranker.rank(scored_df)

        tables = {
            "stock_snapshot": snapshot,
            "stock_daily": self._history_to_table(history_map),
            "stock_risk_flags": st_flags,
            "industry_board": industry_board,
            "industry_members": industry_members,
            "industry_hist": industry_hist,
            "earnings_report": earnings_report,
            "earnings_fast_report": earnings_fast_report,
            "earnings_forecast": earnings_forecast,
            "balance_sheet": balance_sheet,
            "income_statement": income_statement,
            "cashflow_statement": cashflow_statement,
            "financial_indicators": self._indicator_to_table(financial_indicator_map),
            "northbound_stock": northbound_stock,
            "northbound_board": northbound_board,
        }

        exported_paths = (
            self.reporter.export(ranked_df, extra_tables={"snapshot": snapshot.head(500), "industry_board": industry_board})
            if export
            else {}
        )
        return PipelineResult(ranked=ranked_df, exported_paths=exported_paths, tables=tables)

    def _load_histories(self, codes: list[str], start_date: str, end_date: str, adjust: str) -> dict[str, pd.DataFrame]:
        history_map: dict[str, pd.DataFrame] = {}
        for code in codes:
            try:
                history_map[code] = self.loader.load_stock_history(code, start_date, end_date, adjust=adjust)
            except Exception as exc:  # pragma: no cover
                logger.warning("history load failed for %s: %s", code, exc)
                history_map[code] = pd.DataFrame()
        return history_map

    def _load_industry_context(
        self,
        industry_board: pd.DataFrame,
        start_date: str,
        end_date: str,
        max_boards: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if industry_board.empty or "board_name" not in industry_board.columns:
            return pd.DataFrame(), pd.DataFrame()

        board_names = (
            industry_board.sort_values("total_mv", ascending=False)
            .head(max_boards)["board_name"]
            .astype(str)
            .tolist()
        )

        members_tables = []
        hist_tables = []
        for board_name in board_names:
            try:
                members_tables.append(self.loader.load_industry_members(board_name))
            except Exception as exc:  # pragma: no cover
                logger.warning("industry members load failed for %s: %s", board_name, exc)
            try:
                hist_tables.append(self.loader.load_industry_history(board_name, start_date, end_date))
            except Exception as exc:  # pragma: no cover
                logger.warning("industry hist load failed for %s: %s", board_name, exc)

        members = pd.concat(members_tables, ignore_index=True) if members_tables else pd.DataFrame()
        hist = pd.concat(hist_tables, ignore_index=True) if hist_tables else pd.DataFrame()
        return members, hist

    def _safe_load_financial_indicator(self, code: str) -> pd.DataFrame:
        try:
            return self.loader.load_financial_indicator(code, start_year="2020")
        except Exception as exc:  # pragma: no cover
            logger.warning("financial indicator load failed for %s: %s", code, exc)
            return pd.DataFrame()

    def _safe_load_individual_info(self, code: str) -> pd.DataFrame:
        try:
            return self.loader.load_individual_info(code)
        except Exception as exc:  # pragma: no cover
            logger.warning("individual info load failed for %s: %s", code, exc)
            return pd.DataFrame()

    def _safe_load_hsgt_hold_stock(self, market: str, indicator: str) -> pd.DataFrame:
        try:
            return self.loader.load_hsgt_hold_stock(market=market, indicator=indicator)
        except Exception as exc:  # pragma: no cover
            logger.warning("northbound stock load failed: %s", exc)
            return pd.DataFrame()

    def _safe_load_hsgt_board_rank(self, symbol: str, indicator: str) -> pd.DataFrame:
        try:
            return self.loader.load_hsgt_board_rank(symbol=symbol, indicator=indicator)
        except Exception as exc:  # pragma: no cover
            logger.warning("northbound board rank load failed: %s", exc)
            return pd.DataFrame()

    @staticmethod
    def _row_by_code(df: pd.DataFrame | None, code: str) -> pd.Series | None:
        if df is None or df.empty or "code" not in df.columns:
            return None
        rows = df.loc[df["code"].astype(str) == str(code)]
        if rows.empty:
            return None
        return rows.iloc[0]

    @staticmethod
    def _build_industry_map(
        filtered: pd.DataFrame,
        earnings_report: pd.DataFrame,
        industry_members: pd.DataFrame,
    ) -> dict[str, str]:
        mapping: dict[str, str] = {}

        if not earnings_report.empty and {"code", "industry"}.issubset(earnings_report.columns):
            for _, row in earnings_report[["code", "industry"]].dropna().iterrows():
                mapping[str(row["code"])] = str(row["industry"])

        if not industry_members.empty and {"code", "board_name"}.issubset(industry_members.columns):
            for _, row in industry_members[["code", "board_name"]].dropna().iterrows():
                mapping.setdefault(str(row["code"]), str(row["board_name"]))

        for code in filtered["code"].astype(str).tolist():
            mapping.setdefault(code, "unknown")
        return mapping

    @staticmethod
    def _build_industry_strength_map(industry_board: pd.DataFrame) -> dict[str, float]:
        if industry_board.empty or "board_name" not in industry_board.columns:
            return {}
        out = {}
        for _, row in industry_board.iterrows():
            name = str(row.get("board_name", ""))
            pct = pd.to_numeric(pd.Series([row.get("pct_chg", 0.0)]), errors="coerce").iloc[0]
            if pct > 1:
                pct /= 100
            out[name] = float(pct) if pd.notna(pct) else 0.0
        return out

    @staticmethod
    def _build_board_rank_map(board_rank: pd.DataFrame) -> dict[str, float]:
        if board_rank.empty:
            return {}
        name_col = "board_name" if "board_name" in board_rank.columns else "name" if "name" in board_rank.columns else None
        if name_col is None:
            return {}

        value_candidates = [
            "pct_chg",
            "today_estimated_net_add_mv",
            "today_estimated_net_add_ratio",
            "net_add_mv",
        ]

        out: dict[str, float] = {}
        for _, row in board_rank.iterrows():
            key = str(row.get(name_col, ""))
            value = float("nan")
            for c in value_candidates:
                if c in row.index:
                    value = pd.to_numeric(pd.Series([row.get(c)]), errors="coerce").iloc[0]
                    if pd.notna(value):
                        break
            if pd.notna(value):
                if abs(value) > 1:
                    value /= 100
                out[key] = float(value)
        return out

    @staticmethod
    def _industry_median(df: pd.DataFrame, industry_map: dict[str, str], industry: str, col: str) -> float | None:
        if col not in df.columns:
            return None
        data = df.copy()
        data["industry"] = data["code"].astype(str).map(industry_map)
        subset = data.loc[data["industry"] == industry, col]
        num = pd.to_numeric(subset, errors="coerce").dropna()
        if num.empty:
            return None
        return float(num.median())

    @staticmethod
    def _industry_hist_momentum(industry_hist: pd.DataFrame, industry: str) -> float:
        if industry_hist.empty or "board_name" not in industry_hist.columns:
            return 0.0
        subset = industry_hist.loc[industry_hist["board_name"].astype(str) == industry].copy()
        if subset.empty or "close" not in subset.columns:
            return 0.0
        if "date" in subset.columns:
            subset = subset.sort_values("date")
        close = pd.to_numeric(subset["close"], errors="coerce").dropna()
        if len(close) < 20:
            return 0.0
        prev = close.iloc[-20]
        curr = close.iloc[-1]
        if prev == 0:
            return 0.0
        return float((curr - prev) / prev)

    @staticmethod
    def _history_to_table(history_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows = []
        for code, df in history_map.items():
            if df is None or df.empty:
                continue
            tmp = df.copy()
            tmp["code"] = code
            rows.append(tmp)
        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)

    @staticmethod
    def _indicator_to_table(ind_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows = []
        for code, df in ind_map.items():
            if df is None or df.empty:
                continue
            tmp = df.copy()
            tmp["code"] = code
            rows.append(tmp)
        if not rows:
            return pd.DataFrame()
        return pd.concat(rows, ignore_index=True)
