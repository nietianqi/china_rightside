from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

from china_rightside.config import ExportConfig


@dataclass(slots=True)
class ReportGenerator:
    config: ExportConfig

    def export(self, ranked_df: pd.DataFrame, extra_tables: dict[str, pd.DataFrame] | None = None) -> dict[str, str]:
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = output_dir / f"{self.config.basename_prefix}_{stamp}"
        formats = {fmt.lower() for fmt in self.config.formats}

        paths: dict[str, str] = {}

        if "csv" in formats:
            csv_path = f"{base}.csv"
            ranked_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            paths["csv"] = csv_path

        if "json" in formats:
            json_path = f"{base}.json"
            ranked_df.to_json(json_path, orient="records", force_ascii=False, indent=2)
            paths["json"] = json_path

        if "excel" in formats:
            excel_path = f"{base}.xlsx"
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                ranked_df.to_excel(writer, index=False, sheet_name="ranked")
                if extra_tables:
                    for name, table in extra_tables.items():
                        sheet = str(name)[:31]
                        table.to_excel(writer, index=False, sheet_name=sheet)
            paths["excel"] = excel_path

        return paths

    def export_data_tables(self, tables: dict[str, pd.DataFrame]) -> dict[str, str]:
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}

        for name, df in tables.items():
            path = output_dir / f"{name}.csv"
            df.to_csv(path, index=False, encoding="utf-8-sig")
            paths[name] = str(path)

        return paths
