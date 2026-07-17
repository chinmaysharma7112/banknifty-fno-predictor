"""
Fetch Yes Bank data from Yahoo Finance.

Source pattern: https://stackoverflow.com/a/69687875 (CC BY-SA 4.0)

Yahoo limits (cannot be bypassed):
  - 1m  : ~7 days only   — NOT 5 years
  - 5m  : ~60 days
  - 1h  : ~730 days (~2 years)
  - 1d  : several years  — daily bars only (not usable for 2-min model)

For 5 years of 1-minute YESBANK you need YESBANK_minute.csv (same source as CANBK/HDFC).
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fetch_public_data import _to_pipeline_rows

TICKER = "YESBANK.NS"
SYMBOL = "YESBANK_FUT"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "yahoo"


def download_yesbank() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Yahoo Finance limits for Indian stocks:")
    print("  1-minute  -> ~7 days max (Stack Overflow example uses period='5d', not 5 years)")
    print("  1-hour    -> ~730 days max")
    print("  1-day     -> ~5 years (daily only)\n")

    # --- 1-minute (last ~7 days) — useful for recent top-up only ---
    print("Downloading 1-minute (period=7d)...")
    m1 = yf.download(TICKER, period="7d", interval="1m", progress=False, auto_adjust=True)
    if m1 is not None and not m1.empty:
        rows = _to_pipeline_rows(SYMBOL, m1)
        path = OUT_DIR / "YESBANK_1m_7d.csv"
        rows.to_csv(path, index=False)
        print(f"  Saved {len(rows):,} rows -> {path}")
        print(f"  Range: {rows['timestamp'].min()} .. {rows['timestamp'].max()}")
    else:
        print("  No 1-minute data returned.")

    # --- 1-hour (last ~2 years) — coarse; not ideal for 2-min model ---
    print("\nDownloading 1-hour (period=730d)...")
    h1 = yf.download(TICKER, period="730d", interval="1h", progress=False, auto_adjust=True)
    if h1 is not None and not h1.empty:
        path = OUT_DIR / "YESBANK_1h_730d.csv"
        h1.reset_index().to_csv(path, index=False)
        print(f"  Saved {len(h1):,} rows -> {path}")
        print(f"  Range: {h1.index.min()} .. {h1.index.max()}")
    else:
        print("  No 1-hour data returned.")

    # --- Daily (5 years) — for charts only, NOT for 2-min pipeline ---
    print("\nDownloading daily (period=5y)...")
    d1 = yf.download(TICKER, period="5y", interval="1d", progress=False, auto_adjust=True)
    if d1 is not None and not d1.empty:
        path = OUT_DIR / "YESBANK_1d_5y.csv"
        d1.reset_index().to_csv(path, index=False)
        print(f"  Saved {len(d1):,} rows -> {path}")
        print(f"  Range: {d1.index.min()} .. {d1.index.max()}")
    else:
        print("  No daily data returned.")

    # --- SO example: filter a 1-hour window (demo) ---
    if h1 is not None and not h1.empty:
        start = datetime(2026, 7, 10, 9, 15, 0)
        end = datetime(2026, 7, 10, 10, 30, 0)
        tz = h1.index.tz
        if tz is not None:
            start = pd.Timestamp(start).tz_localize(tz)
            end = pd.Timestamp(end).tz_localize(tz)
        filtered = h1[start:end]
        print(f"\nFiltered 1h slice (SO pattern): {len(filtered)} rows")

    print("\nFor 2023-2026 1-minute gap: use YESBANK_minute.csv (same as CANBK), not Yahoo.")


if __name__ == "__main__":
    download_yesbank()
