# Bank Nifty daily / multi-day predictor

Standalone **EOD / multi-day** Bank Nifty options research stack.

This repo is intentionally **separate** from [`banknifty-fno-predictor`](../banknifty-fno-predictor) (intraday OHLC + paper/live). Do not merge the two codebases — different horizons, features, cost models, and closed research chapters.

## Relation to the intraday project

| | This repo | `banknifty-fno-predictor` |
|--|-----------|---------------------------|
| Horizon | Daily / multi-day (`FORWARD_DAYS`) | Intraday 2m–session (frozen negative) |
| Status | Active Track A | Frozen OHLC negative; tick Track B later |
| Parent negative | Reference only: `NEG-2026-07-12` | Authoritative archive lives there |

Reusable ideas (DSR, purge/embargo, WF structure) were copied in — not shared as a live dependency.

## Quick start

```bash
pip install -r requirements.txt
python scripts/fetch_macro_daily.py
python scripts/run_daily_baseline.py
```

Data: `data/kite/history_max_day.csv` (+ Yahoo VIX/USDINR, FII/DII caches under `data/`).

## Freeze

See `config_daily_freeze.py` (`2026-07-12-daily-freeze-v1`).
