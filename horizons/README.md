# Multi-horizon layout

All Bank Nifty prediction stacks live in **one project**. Use the root CLI:

```bash
python cli.py <horizon> <mode> [flags...]
```

| Horizon | Location | Bar size | Forward target | Primary command |
|---------|----------|----------|----------------|-----------------|
| `min` | project root (`config.py`, `src/`, `scripts/`) | 1 minute | 2 minutes | `python cli.py min backtest` |
| `sec` | `horizons/sec/` | 1 second | 2–30 seconds | `python cli.py sec paper` |
| `day` | `horizons/day/` | 1 day | 1–5 days | `python cli.py day baseline` |

## Quick start

```bash
# Minute stack — walk-forward backtest
python cli.py min backtest

# Second stack — paper CE/PE (dry run, no Kite)
python cli.py sec paper --dry-run --seconds 120

# Daily stack — purged walk-forward
python cli.py day baseline --forward-days 2
```

## Shared setup

- **Kite auth** (min or sec): copy `.env.example` → `.env`, then `python cli.py min kite-login`
- **Data**: large CSV/parquet under `data/` (gitignored). Min stack Kite 1m data is shared with sec blind sims.
- Each horizon keeps its own `config.py` so tuning one stack does not affect the others.

## Why not one merged model file?

The three stacks use different label horizons, feature sets, and execution loops (batch WF vs 1s WebSocket vs EOD panel). The unified CLI dispatches to the right stack; configs stay isolated per horizon.
