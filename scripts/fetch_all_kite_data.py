"""
Fetch from Kite everything we need for Bank Nifty F&O modeling:
  1) BANKNIFTY_FUT + 8 index banks (1-min) — refresh train/live
  2) ALL currently listed BANKNIFTY CE/PE (1-min, last N days)

Note: Kite instruments() only returns *currently listed* contracts.
Expired weeklies are not available unless already saved (e.g. sim/ Jul 8-10).
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, PRIMARY_BANK_SYMBOLS, TARGET_SYMBOL, TRADING
from src.kite_client import (
    BANK_KITE_SYMBOLS,
    DEFAULT_KITE_HISTORY,
    _candles_to_rows,
    find_banknifty_fut_token,
    get_kite,
    kite_configured,
)
from src.kite_options import _load_bnf_options

OUT = DATA_DIR / "kite"
OPT_DIR = OUT / "options"


def fetch_underlyings(days: int, pause: float) -> pd.DataFrame:
    kite = get_kite()
    end = datetime.now()
    start = end - timedelta(days=days)
    frames: list[pd.DataFrame] = []

    bnf_sym, bnf_token = find_banknifty_fut_token(kite)
    print(f"\n[1/2] Underlyings  {start.date()} -> {end.date()}")
    print(f"  FUT {bnf_sym}")
    candles = kite.historical_data(bnf_token, start, end, interval="minute")
    part = _candles_to_rows(TARGET_SYMBOL, candles)
    if not part.empty:
        frames.append(part)
        print(f"    BANKNIFTY_FUT: {len(part):,} bars")
    time.sleep(pause)

    nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in kite.instruments("NSE")}
    for pipe, nse_sym in BANK_KITE_SYMBOLS.items():
        tok = nse.get(nse_sym)
        if not tok:
            print(f"    skip {pipe}: no token")
            continue
        try:
            candles = kite.historical_data(tok, start, end, interval="minute")
            part = _candles_to_rows(pipe, candles)
            if not part.empty:
                frames.append(part)
                print(f"    {pipe}: {len(part):,} bars")
        except Exception as exc:
            print(f"    skip {pipe}: {exc}")
        time.sleep(pause)

    if not frames:
        raise RuntimeError("No underlying candles")
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])


def fetch_all_bnf_options(
    days: int,
    pause: float,
    max_expiries: int | None,
) -> pd.DataFrame:
    kite = get_kite()
    opts = _load_bnf_options(kite)
    expiries = sorted({i["expiry"] for i in opts})
    if max_expiries:
        expiries = expiries[:max_expiries]
    selected = [i for i in opts if i["expiry"] in set(expiries)]

    # snapshot instrument master
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    master = pd.DataFrame(
        [
            {
                "tradingsymbol": i["tradingsymbol"],
                "instrument_token": int(i["instrument_token"]),
                "expiry": i["expiry"],
                "strike": float(i["strike"]),
                "option_type": i["instrument_type"],
                "lot_size": int(i.get("lot_size") or TRADING["lot_size"]),
            }
            for i in selected
        ]
    )
    master_path = OPT_DIR / "bnf_options_instruments.csv"
    master.to_csv(master_path, index=False)
    print(f"\n[2/2] Options master -> {master_path} ({len(master)} contracts)")
    print(f"  Expiries: {expiries}")

    end = datetime.now()
    start = end - timedelta(days=min(days, 60))  # Kite 1m max ~60d / request
    frames: list[pd.DataFrame] = []
    ok = fail = 0
    total = len(selected)
    t0 = time.time()

    for n, row in enumerate(selected, 1):
        sym = row["tradingsymbol"]
        tok = int(row["instrument_token"])
        try:
            candles = kite.historical_data(
                tok, start, end, interval="minute", oi=True
            )
            part = _candles_to_rows(sym, candles)
            if part.empty:
                fail += 1
            else:
                part["strike"] = float(row["strike"])
                part["option_type"] = row["instrument_type"]
                part["expiry"] = str(row["expiry"])
                part["lot_size"] = int(row.get("lot_size") or TRADING["lot_size"])
                frames.append(part)
                ok += 1
        except Exception as exc:
            fail += 1
            if fail <= 8:
                print(f"  skip {sym}: {exc}")
        if n % 25 == 0 or n == total:
            elapsed = time.time() - t0
            rate = n / max(elapsed, 1)
            eta = (total - n) / max(rate, 0.01)
            print(
                f"  {n}/{total} ok={ok} fail={fail} "
                f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m"
            )
        time.sleep(pause)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    return out.sort_values(["timestamp", "symbol"])


def merge_into_history(under: pd.DataFrame) -> None:
    """Append new underlying bars into history_3y if present."""
    hist = DEFAULT_KITE_HISTORY
    if not hist.exists():
        under.to_csv(hist, index=False)
        print(f"Created {hist}")
        return
    old = pd.read_csv(hist, parse_dates=["timestamp"])
    # only merge underlying symbols (not options columns mismatch)
    under_syms = {TARGET_SYMBOL, *PRIMARY_BANK_SYMBOLS}
    old_u = old[old["symbol"].isin(under_syms)]
    new_u = under[under["symbol"].isin(under_syms)]
    merged = pd.concat([old_u, new_u], ignore_index=True)
    merged = merged.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    merged = merged.sort_values(["timestamp", "symbol"])
    # keep any option rows that were in history
    old_opt = old[~old["symbol"].isin(under_syms)]
    if len(old_opt):
        merged = pd.concat([merged, old_opt], ignore_index=True)
        merged = merged.sort_values(["timestamp", "symbol"])
    merged.to_csv(hist, index=False)
    print(
        f"Updated {hist}: {merged.timestamp.min()} -> {merged.timestamp.max()} "
        f"rows={len(merged):,}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch BNF+banks+all CE/PE from Kite")
    ap.add_argument("--days", type=int, default=60, help="Calendar days of 1-min history")
    ap.add_argument("--pause", type=float, default=0.35, help="Seconds between API calls")
    ap.add_argument(
        "--max-expiries",
        type=int,
        default=3,
        help="How many nearest BNF expiries to pull (default 3 = ~950 contracts)",
    )
    ap.add_argument(
        "--all-expiries",
        action="store_true",
        help="Pull every listed expiry (1026+ contracts, slower)",
    )
    ap.add_argument("--skip-underlyings", action="store_true")
    ap.add_argument("--skip-options", action="store_true")
    args = ap.parse_args()

    if not kite_configured():
        print("Run: python scripts/kite_login.py")
        sys.exit(1)

    OUT.mkdir(parents=True, exist_ok=True)
    OPT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_underlyings:
        under = fetch_underlyings(args.days, args.pause)
        under.to_csv(OUT / "train_1min.csv", index=False)
        # last 5 calendar days -> live
        cut = under.timestamp.max() - pd.Timedelta(days=5)
        live = under[under.timestamp >= cut]
        live.to_csv(OUT / "live_1min.csv", index=False)
        print(f"Saved train_1min.csv ({len(under):,} rows)")
        print(f"Saved live_1min.csv ({len(live):,} rows)")
        merge_into_history(under)

    if not args.skip_options:
        max_exp = None if args.all_expiries else args.max_expiries
        opt = fetch_all_bnf_options(args.days, args.pause, max_exp)
        if opt.empty:
            print("No option bars downloaded")
            sys.exit(1)
        out_path = OPT_DIR / f"bnf_all_cepe_{args.days}d_1min.csv"
        opt.to_csv(out_path, index=False)
        print(
            f"\nSaved {out_path}\n"
            f"  rows={len(opt):,} symbols={opt.symbol.nunique()} "
            f"{opt.timestamp.min()} -> {opt.timestamp.max()}"
        )
        # also write a compact summary
        summary = (
            opt.groupby(["expiry", "option_type", "strike"], as_index=False)
            .agg(bars=("close", "count"), last_close=("close", "last"))
        )
        summary.to_csv(OPT_DIR / "bnf_all_cepe_summary.csv", index=False)
        print(f"Summary -> {OPT_DIR / 'bnf_all_cepe_summary.csv'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
