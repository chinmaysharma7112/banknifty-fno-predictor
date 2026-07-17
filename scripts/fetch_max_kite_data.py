"""
Pull maximum available history from Kite Connect.

1) 1-minute: BNF (NIFTY BANK index) + 8 banks from ~2015 (Kite minute floor)
2) Daily: same symbols as far back as Kite returns (often 1990s–2005+)
3) Options: already limited to currently listed CE/PE (~60d) — optional refresh

Usage:
  python scripts/fetch_max_kite_data.py
  python scripts/fetch_max_kite_data.py --skip-minute   # daily only
  python scripts/fetch_max_kite_data.py --skip-daily
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, TARGET_SYMBOL
from src.kite_client import (
    BANK_KITE_SYMBOLS,
    DEFAULT_KITE_HISTORY,
    _candles_to_rows,
    _fetch_minute_chunks,
    find_banknifty_fut_token,
    find_banknifty_index_token,
    get_kite,
    kite_configured,
)

OUT = DATA_DIR / "kite"
# Kite minute data typically starts early 2015
MINUTE_START = datetime(2015, 1, 1, 9, 15)
# Try far back for daily; API returns whatever it has
DAILY_START = datetime(2000, 1, 1)


def _day_chunks(
    kite,
    token: int,
    symbol: str,
    start: datetime,
    end: datetime,
    pause: float,
) -> pd.DataFrame:
    """Daily candles in <=2000-day chunks."""
    parts: list[pd.DataFrame] = []
    cur = start
    chunk = timedelta(days=1990)
    while cur < end:
        chunk_end = min(cur + chunk, end)
        try:
            candles = kite.historical_data(token, cur, chunk_end, interval="day")
            part = _candles_to_rows(symbol, candles)
            if not part.empty:
                parts.append(part)
                print(
                    f"    {symbol} day {cur.date()} -> {chunk_end.date()}: "
                    f"{len(part):,} bars"
                )
        except Exception as exc:
            print(f"    {symbol} day fail {cur.date()}: {exc}")
        time.sleep(pause)
        cur = chunk_end + timedelta(days=1)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates(subset=["timestamp", "symbol"], keep="last").sort_values(
        "timestamp"
    )


def fetch_minute_max(pause: float) -> Path:
    kite = get_kite()
    end = datetime.now()
    start = MINUTE_START
    print(f"\n=== 1-MINUTE MAX ===\n{start.date()} -> {end.date()}\n")
    frames: list[pd.DataFrame] = []

    bnf_sym, _ = find_banknifty_fut_token(kite)
    print(f"Live BNF FUT: {bnf_sym}")
    idx = find_banknifty_index_token(kite)
    if not idx:
        raise RuntimeError("NIFTY BANK index token not found")
    print("BANKNIFTY via NIFTY BANK index...")
    bnf = _fetch_minute_chunks(kite, idx, TARGET_SYMBOL, start, end, False, pause)
    if not bnf.empty:
        frames.append(bnf)
        print(
            f"  BNF span: {bnf.timestamp.min()} -> {bnf.timestamp.max()} "
            f"({len(bnf):,} bars)"
        )

    nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in kite.instruments("NSE")}
    for pipe, nse_sym in BANK_KITE_SYMBOLS.items():
        tok = nse.get(nse_sym)
        if not tok:
            print(f"  skip {pipe}")
            continue
        print(f"{pipe} ({nse_sym})...")
        part = _fetch_minute_chunks(kite, tok, pipe, start, end, False, pause)
        if not part.empty:
            frames.append(part)
            print(
                f"  span: {part.timestamp.min()} -> {part.timestamp.max()} "
                f"({len(part):,} bars)"
            )

    if not frames:
        raise RuntimeError("No minute data")
    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    out = OUT / "history_max_1min.csv"
    combined.to_csv(out, index=False)
    # Keep pipeline default path updated
    combined.to_csv(DEFAULT_KITE_HISTORY, index=False)
    print(f"\nSaved {len(combined):,} rows -> {out}")
    print(f"Also wrote -> {DEFAULT_KITE_HISTORY}")
    return out


def fetch_daily_max(pause: float) -> Path:
    kite = get_kite()
    end = datetime.now()
    start = DAILY_START
    print(f"\n=== DAILY MAX ===\n{start.date()} -> {end.date()}\n")
    frames: list[pd.DataFrame] = []

    idx = find_banknifty_index_token(kite)
    if idx:
        print("BANKNIFTY (NIFTY BANK index) daily...")
        part = _day_chunks(kite, idx, TARGET_SYMBOL, start, end, pause)
        if not part.empty:
            frames.append(part)

    # Also continuous FUT day if available
    try:
        bnf_sym, bnf_tok = find_banknifty_fut_token(kite)
        print(f"BANKNIFTY FUT continuous day ({bnf_sym})...")
        candles = kite.historical_data(
            bnf_tok, start, end, interval="day", continuous=True
        )
        # continuous day may use different shape — map carefully
        if candles:
            fut = _candles_to_rows("BANKNIFTY_FUT_CONT", candles)
            if not fut.empty:
                frames.append(fut)
                print(f"  CONT span: {fut.timestamp.min()} -> {fut.timestamp.max()}")
    except Exception as exc:
        print(f"  continuous FUT day skipped: {exc}")

    nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in kite.instruments("NSE")}
    for pipe, nse_sym in BANK_KITE_SYMBOLS.items():
        tok = nse.get(nse_sym)
        if not tok:
            continue
        print(f"{pipe} daily...")
        part = _day_chunks(kite, tok, pipe, start, end, pause)
        if not part.empty:
            frames.append(part)

    if not frames:
        raise RuntimeError("No daily data")
    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    out = OUT / "history_max_day.csv"
    combined.to_csv(out, index=False)
    print(f"\nSaved {len(combined):,} rows -> {out}")
    for sym, g in combined.groupby("symbol"):
        print(f"  {sym}: {g.timestamp.min().date()} -> {g.timestamp.max().date()} n={len(g)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", type=float, default=0.40)
    ap.add_argument("--skip-minute", action="store_true")
    ap.add_argument("--skip-daily", action="store_true")
    args = ap.parse_args()

    if not kite_configured():
        print("Run: python scripts/kite_login.py")
        sys.exit(1)

    OUT.mkdir(parents=True, exist_ok=True)
    print("Kite MAX pull")
    print("  Options: already maxed for listed CE/PE (~60d) in data/kite/options/")
    print("  Minute floor ~2015 | Daily as far as Kite has\n")

    if not args.skip_daily:
        fetch_daily_max(args.pause)
    if not args.skip_minute:
        print(
            "\nNOTE: full 1-min from 2015 takes ~1–3 hours (rate limits). "
            "Leaving it running...\n"
        )
        fetch_minute_max(args.pause)

    print("\nALL DONE.")


if __name__ == "__main__":
    main()
