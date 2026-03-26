# China Right Side (AKShare A-share MVP)

A-share stock screening and fair-value estimation system powered by AKShare.

## Features

- Unified AKShare data loader with retry, timeout, and local file cache.
- Base filters: ST exclusion, liquidity threshold, market-cap threshold, abnormal movement guard.
- Technical scanner: low-position, sideways compression, secondary washout, launch confirmation, industry/northbound resonance.
- Fundamental scorer: profitability, growth/recovery, cashflow quality, leverage.
- Valuation engine: PE/PB percentile style, ROE-adjusted PB, dividend reverse valuation, fair value range.
- Catalyst scorer: earnings forecast/fast report, northbound ranking, industry momentum.
- Weighted total ranking with interpretable reasons and risk flags.
- Batch run and export to CSV/Excel/JSON.

## Project Structure

- `src/china_rightside/modules/data_loader.py`: AKShare interface layer.
- `src/china_rightside/modules/base_filter.py`: Base filtering rules.
- `src/china_rightside/modules/technical_scanner.py`: Technical pattern scoring.
- `src/china_rightside/modules/fundamental_scorer.py`: Fundamental scoring.
- `src/china_rightside/modules/valuation_engine.py`: Fair value estimation.
- `src/china_rightside/modules/catalyst_scorer.py`: Catalyst scoring.
- `src/china_rightside/modules/total_ranker.py`: Weighted final ranking.
- `src/china_rightside/modules/report_generator.py`: Report export.
- `src/china_rightside/pipeline.py`: End-to-end orchestration.
- `config/default_config.json`: All thresholds/weights/export settings.

## Install

```bash
pip install -e .
```

## Run

```bash
python main.py --max-symbols 200 --adjust qfq --top 30
```

Optional:

```bash
python main.py --config config/default_config.json --export-tables
```

## Core Outputs

- `code`, `name`, `industry`, `latest_price`
- `technical_score`, `fundamental_score`, `valuation_score`, `catalyst_score`, `total_score`
- `fair_value_bear`, `fair_value_base`, `fair_value_bull`, `fair_value_mid`, `upside_to_mid`
- `selected_reasons`, `risk_flags`, `valuation_reason`, `valuation_confidence`

## Notes

- AKShare data quality can vary by day and source endpoint.
- The current version is an MVP and prioritizes stable data pipeline and explainable ranking.
- Backtesting and web UI are intentionally left as next-phase extensions.

