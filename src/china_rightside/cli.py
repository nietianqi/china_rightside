from __future__ import annotations

import argparse
from pathlib import Path

from china_rightside.config import load_config
from china_rightside.pipeline import ChinaRightSidePipeline
from china_rightside.utils.logging_utils import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="China Right Side A-share scanner")
    parser.add_argument("--config", type=str, default=None, help="Path to config JSON")
    parser.add_argument("--start-date", type=str, default=None, help="YYYYMMDD")
    parser.add_argument("--end-date", type=str, default=None, help="YYYYMMDD")
    parser.add_argument("--max-symbols", type=int, default=None)
    parser.add_argument("--adjust", type=str, default=None, choices=["", "qfq", "hfq"])
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--export-tables", action="store_true")
    parser.add_argument("--log-level", type=str, default="INFO")
    parser.add_argument("--top", type=int, default=30)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    setup_logging(args.log_level)

    config = load_config(args.config)
    pipeline = ChinaRightSidePipeline(config)
    result = pipeline.run(
        start_date=args.start_date,
        end_date=args.end_date,
        max_symbols=args.max_symbols,
        adjust=args.adjust,
        export=not args.no_export,
    )

    top_n = max(1, args.top)
    print(result.ranked.head(top_n).to_string(index=False))

    if args.export_tables:
        table_paths = pipeline.reporter.export_data_tables(result.tables)
        print("\nData tables exported:")
        for name, path in table_paths.items():
            print(f"- {name}: {Path(path).as_posix()}")

    if result.exported_paths:
        print("\nRanking exported:")
        for fmt, path in result.exported_paths.items():
            print(f"- {fmt}: {Path(path).as_posix()}")


if __name__ == "__main__":
    main()
