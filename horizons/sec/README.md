# banknifty-sec-predictor

Sub-minute (2/5/10/20/30s) Bank Nifty **CE/PE paper** system. Sibling of `banknifty-fno-predictor` (1-min) and `banknifty-daily-predictor` (daily). **No live orders.**

## What this is

Rules-first multi-horizon votes → sticky HOLD/exit policy → risk gates → paper CE/PE with Zerodha-style charges. Live Kite ticks → Parquet. Phase 1b adds EWMA/z-score/adaptive weights/latency watchdog; Phase 2 blends River online models (same policy shell).

## Locked policy

1. Loop ~1s: update BNF fut + 14 banks + ATM±2 CE/PE quotes  
2. Each horizon votes BUY / SELL / FLAT (signed return + bank breadth)  
3. **Entry:** longer-horizon consensus (10s+), pass risk / liquidity / TOD gates  
4. **Conflict:** 2s SELL but 5s+ BUY → **HOLD**  
5. **Stop:** premium loss from entry > 10% → exit + cooldown  
6. **Exit:** longer horizons flip against you **or** take-profit  
7. **Dip:** underwater but longer still with you and above stop → hold  

## Setup

```bash
cd C:\Users\chinm\Projects\banknifty-sec-predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python scripts/kite_login.py
```

## Run paper loop

```bash
python scripts/run_paper_sec.py --capital 5000
python scripts/run_paper_sec.py --capital 5000 --ml
```

Live paper: gross P&L while open; **charges applied at each exit** into capital and into `output/paper/transactions_YYYY-MM-DD.csv` (brokerage/STT/exchange/SEBI/stamp/GST). Session end prints gross → charges → net.

Dry-run / after hours:

```bash
python scripts/run_paper_sec.py --dry-run
python scripts/run_paper_sec.py --ignore-tod   # after-hours live quotes only
```

Chain snapshots (ATM±2 bid/ask/OI) write to `data/record/chain_YYYY-MM-DD.parquet` every `CHAIN_SNAPSHOT_SEC`. India VIX is polled best-effort and can block entries above `VIX_MAX_FOR_ENTRY`. Sticky HOLD uses **5s+** support vs 2s conflict; entries still need **10s+** consensus.

## Phase 1b / 2 extras

| Feature | How |
|---------|-----|
| EWMA price denoise | Online EWMA on push; returns use smoothed path (`USE_EWMA_RETURNS`) |
| Z-scored returns | `ret / rolling_std` (`USE_ZSCORE_RETURNS`) |
| Adaptive horizon weights | Hit-rate EWMA after `WEIGHT_WARMUP_SAMPLES` |
| Latency watchdog | Warns if loop ≥200ms; auto-enables Numba after streak |
| Numba kernels | Optional; `pip install numba` + `--numba` or auto |
| River online ML | Per-horizon logistic; blend with rules when warm |
| NIFTY 50 tick | Optional relative-strength soft filter + River feature |
| CUSUM gate | Optional (`CUSUM_GATE_ENABLED=False` by default) |
| DuckDB queries | `scripts/query_record.py` (pandas fallback) |

**Not added:** Kalman (EWMA enough), ADX (noisy at 1s).

Warm River from Parquet (or synth if no files yet):

```bash
python scripts/train_river_offline.py --synth
python scripts/train_river_offline.py --parquet data/record/ticks_YYYY-MM-DD.parquet
```

Models save to `data/models/river_horizons.pkl`.

## Data / Kite

- Kite Connect + WebSocket; **no** multi-year second CE/PE history — forward paper + record only  
- BNF fut + 14 banks + ATM±2 CE/PE — stay under ticker limits  
- VIX: best-effort only  
- Charges on every paper round-trip  

## Non-goals

- No merge into the 1-min or daily repos  
- No profitability claim until forward paper sample is large enough  
- No live orders  
