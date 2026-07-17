"""Fetch real Bank Nifty CE/PE 1-min candles for a simulation day (Kite)."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, OPTION_MODEL, TRADING
from src.kite_client import _candles_to_rows, get_kite, kite_configured
from src.kite_options import _load_bnf_options, atm_strike, nearest_expiry_options


OUT_DIR = DATA_DIR / "kite" / "sim"


def fetch_day_option_chain(
    day: str,
    spot: float,
    strikes_each_side: int = 8,
    pause: float = 0.4,
    cheap_otm_extra: int = 40,
) -> pd.DataFrame:
    """
    Fetch 1-min OHLCV+OI for CE and PE around ATM for one calendar day.
    Also pulls far OTM strikes so Rs 1k accounts can trade.
    Kite does NOT provide historical ticks — minute is finest.
    """
    kite = get_kite()
    day_d = datetime.strptime(day, "%Y-%m-%d").date()
    start = datetime(day_d.year, day_d.month, day_d.day, 9, 15)
    end = datetime(day_d.year, day_d.month, day_d.day, 15, 30)

    opts = _load_bnf_options(kite)
    expiries = sorted({i["expiry"] for i in opts if i["expiry"] >= day_d})
    if not expiries:
        expiries = sorted({i["expiry"] for i in opts})[-3:]
    expiry = expiries[0]

    atm = atm_strike(spot, OPTION_MODEL["strike_step"])
    step = OPTION_MODEL["strike_step"]
    strikes = set(atm + i * step for i in range(-strikes_each_side, strikes_each_side + 1))
    # Far OTM for small capital: CE above spot, PE below spot
    for i in range(strikes_each_side + 1, cheap_otm_extra + 1):
        strikes.add(atm + i * step)  # CE OTM
        strikes.add(atm - i * step)  # PE OTM

    frames: list[pd.DataFrame] = []
    for strike in sorted(strikes):
        for opt_type in ("CE", "PE"):
            # Skip deep ITM legs we don't need for cheap-OTM force mode
            if opt_type == "CE" and strike < atm - strikes_each_side * step:
                continue
            if opt_type == "PE" and strike > atm + strikes_each_side * step:
                continue
            matches = [
                i
                for i in opts
                if i["expiry"] == expiry
                and float(i["strike"]) == float(strike)
                and i["instrument_type"] == opt_type
            ]
            if not matches:
                continue
            row = matches[0]
            token = int(row["instrument_token"])
            sym = row["tradingsymbol"]
            try:
                candles = kite.historical_data(
                    token, start, end, interval="minute", oi=True
                )
                part = _candles_to_rows(sym, candles)
                if part.empty:
                    continue
                part["strike"] = strike
                part["option_type"] = opt_type
                part["expiry"] = str(expiry)
                part["lot_size"] = int(row.get("lot_size") or TRADING["lot_size"])
                frames.append(part)
                print(f"  {sym}: {len(part)} bars")
            except Exception as exc:
                print(f"  skip {sym}: {exc}")
            time.sleep(pause)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["timestamp", "symbol"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", default="2026-07-10")
    parser.add_argument("--spot", type=float, default=0.0, help="0 = read from BNF file")
    parser.add_argument("--strikes", type=int, default=8)
    parser.add_argument(
        "--cheap-otm",
        type=int,
        default=40,
        help="Extra OTM strikes beyond ATM for small capital (default 40)",
    )
    args = parser.parse_args()

    if not kite_configured():
        print("Run: python scripts/kite_login.py")
        sys.exit(1)

    spot = args.spot
    if spot <= 0:
        live = DATA_DIR / "kite" / "live_1min.csv"
        df = pd.read_csv(live, parse_dates=["timestamp"])
        day = df.loc[
            (df["symbol"] == "BANKNIFTY_FUT")
            & (df["timestamp"].dt.strftime("%Y-%m-%d") == args.day)
        ]
        if day.empty:
            print(f"No BNF bars for {args.day} in live_1min.csv")
            sys.exit(1)
        # use 10:00 bar if present else open
        at10 = day.loc[day["timestamp"].dt.hour * 60 + day["timestamp"].dt.minute >= 10 * 60]
        spot = float((at10.iloc[0] if not at10.empty else day.iloc[0])["close"])
        print(f"Spot from BNF file @ ~10:00: {spot:.2f}")

    print(f"Fetching CE/PE 1-min for {args.day} (ATM+/-{args.strikes} + cheap OTM {args.cheap_otm})...")
    print("NOTE: Kite has NO historical tick/second data — 1-minute is maximum.")
    opt = fetch_day_option_chain(
        args.day,
        spot,
        strikes_each_side=args.strikes,
        cheap_otm_extra=args.cheap_otm,
    )
    if opt.empty:
        print("No option bars returned. Token may be expired or contracts delisted.")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"options_{args.day.replace('-', '')}_1min.csv"
    opt.to_csv(path, index=False)
    print(f"\nSaved {len(opt):,} rows -> {path}")
    print(f"Symbols: {opt['symbol'].nunique()} | strikes: {sorted(opt['strike'].unique())}")


if __name__ == "__main__":
    main()
