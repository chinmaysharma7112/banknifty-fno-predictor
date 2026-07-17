"""
Fetch missing Nifty Bank constituents (beyond the original 8) from Kite
and merge into history_max_1min / history_max_day / history_3y_1min.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, PRIMARY_BANK_SYMBOLS, TARGET_SYMBOL
from src.kite_client import (
    BANK_KITE_SYMBOLS,
    DEFAULT_KITE_HISTORY,
    _candles_to_rows,
    _fetch_minute_chunks,
    get_kite,
    kite_configured,
)

OUT = DATA_DIR / "kite"
MINUTE_START = datetime(2015, 1, 1, 9, 15)
DAILY_START = datetime(2000, 1, 1)

# Original 8 already in max history
HAVE = {
    "HDFCBANK_FUT",
    "ICICIBANK_FUT",
    "SBIN_FUT",
    "KOTAKBANK_FUT",
    "AXISBANK_FUT",
    "PNB_FUT",
    "CANBK_FUT",
    "INDUSINDBK_FUT",
}


def _day_chunks(kite, token, symbol, start, end, pause):
    parts = []
    cur = start
    chunk = timedelta(days=1990)
    while cur < end:
        chunk_end = min(cur + chunk, end)
        try:
            candles = kite.historical_data(token, cur, chunk_end, interval="day")
            part = _candles_to_rows(symbol, candles)
            if not part.empty:
                parts.append(part)
                print(f"    {symbol} day {cur.date()}->{chunk_end.date()}: {len(part):,}")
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


def merge_csv(path: Path, new: pd.DataFrame) -> None:
    if path.exists():
        old = pd.read_csv(path, parse_dates=["timestamp"])
        merged = pd.concat([old, new], ignore_index=True)
    else:
        merged = new
    merged = merged.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    merged = merged.sort_values(["timestamp", "symbol"])
    merged.to_csv(path, index=False)
    print(f"  merged -> {path} rows={len(merged):,} syms={merged.symbol.nunique()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", type=float, default=0.40)
    ap.add_argument(
        "--also-extras",
        action="store_true",
        help="Also pull BANDHANBNK/MAHABANK/RBL/BANKINDIA/INDIANB",
    )
    args = ap.parse_args()

    if not kite_configured():
        print("Run: python scripts/kite_login.py")
        sys.exit(1)

    want = list(PRIMARY_BANK_SYMBOLS)
    if args.also_extras:
        from config import EXTRA_BANK_SYMBOLS

        want += list(EXTRA_BANK_SYMBOLS)
    missing = [s for s in want if s not in HAVE]
    print(f"Nifty Bank primary={len(PRIMARY_BANK_SYMBOLS)}")
    print(f"Fetching missing: {missing}\n")

    kite = get_kite()
    nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in kite.instruments("NSE")}
    end = datetime.now()

    day_frames = []
    min_frames = []
    for pipe in missing:
        nse_sym = BANK_KITE_SYMBOLS.get(pipe)
        tok = nse.get(nse_sym) if nse_sym else None
        if not tok:
            print(f"SKIP {pipe}: no NSE token")
            continue

        print(f"=== {pipe} ({nse_sym}) daily ===")
        d = _day_chunks(kite, tok, pipe, DAILY_START, end, args.pause)
        if not d.empty:
            day_frames.append(d)
            print(f"  daily {d.timestamp.min().date()} -> {d.timestamp.max().date()} n={len(d)}")

        print(f"=== {pipe} ({nse_sym}) 1-min ===")
        m = _fetch_minute_chunks(kite, tok, pipe, MINUTE_START, end, False, args.pause)
        if not m.empty:
            min_frames.append(m)
            print(f"  1m {m.timestamp.min()} -> {m.timestamp.max()} n={len(m):,}")

    if day_frames:
        merge_csv(OUT / "history_max_day.csv", pd.concat(day_frames, ignore_index=True))
    if min_frames:
        new_min = pd.concat(min_frames, ignore_index=True)
        merge_csv(OUT / "history_max_1min.csv", new_min)
        merge_csv(DEFAULT_KITE_HISTORY, new_min)

    # Refresh train (60d) with all 14
    print("\n=== Refresh train_1min (60d, all primary banks) ===")
    start60 = end - timedelta(days=60)
    frames = []
    # include BNF + all primary
    from src.kite_client import find_banknifty_fut_token, find_banknifty_index_token

    idx = find_banknifty_index_token(kite)
    if idx:
        candles = kite.historical_data(idx, start60, end, interval="minute")
        part = _candles_to_rows(TARGET_SYMBOL, candles)
        if not part.empty:
            frames.append(part)
            print(f"  BANKNIFTY_FUT: {len(part):,}")
        time.sleep(args.pause)
    for pipe in PRIMARY_BANK_SYMBOLS:
        nse_sym = BANK_KITE_SYMBOLS[pipe]
        tok = nse.get(nse_sym)
        if not tok:
            continue
        try:
            candles = kite.historical_data(tok, start60, end, interval="minute")
            part = _candles_to_rows(pipe, candles)
            if not part.empty:
                frames.append(part)
                print(f"  {pipe}: {len(part):,}")
        except Exception as exc:
            print(f"  skip {pipe}: {exc}")
        time.sleep(args.pause)
    if frames:
        train = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
        train.to_csv(OUT / "train_1min.csv", index=False)
        cut = train.timestamp.max() - pd.Timedelta(days=5)
        train[train.timestamp >= cut].to_csv(OUT / "live_1min.csv", index=False)
        print(f"Saved train_1min.csv rows={len(train):,} syms={train.symbol.nunique()}")

    print("\nDone — all Nifty Bank constituents fetched.")


if __name__ == "__main__":
    main()
