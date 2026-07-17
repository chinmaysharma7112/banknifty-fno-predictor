"""Backfill ATM CE/PE 1m history from Kite and merge into kite history CSV."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import KITE_TRAIN
from src.kite_client import DEFAULT_KITE_HISTORY, get_kite, kite_configured
from src.kite_options import fetch_atm_options_rolling, merge_option_history_into


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Bank Nifty ATM CE/PE 1m history and merge into kite CSV"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=KITE_TRAIN.get("option_history_days", 60),
        help="Days of option history (weekly ATM roll)",
    )
    parser.add_argument(
        "--history-path",
        type=str,
        default=str(DEFAULT_KITE_HISTORY),
        help="Base kite history CSV (must contain BANKNIFTY_FUT rows)",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.45,
        help="Seconds between Kite API calls",
    )
    args = parser.parse_args()

    if not kite_configured():
        print("Run: python scripts/kite_login.py first")
        sys.exit(1)

    history = Path(args.history_path)
    if not history.exists():
        print(f"Missing {history}")
        print("Run: python scripts/fetch_kite_history.py --years 3")
        sys.exit(1)

    import pandas as pd

    bnf_df = pd.read_csv(history, parse_dates=["timestamp"])
    end = datetime.now()
    start = end - timedelta(days=args.days)

    print(f"Fetching ATM CE/PE options: {start.date()} -> {end.date()}")
    print(f"Base file: {history}\n")

    kite = get_kite()
    opt_df = fetch_atm_options_rolling(kite, bnf_df, start, end, pause_sec=args.pause)
    if opt_df.empty:
        print("No option rows downloaded.")
        sys.exit(1)

    merge_option_history_into(str(history), opt_df)
    print("\nRetrain with options:")
    print("  python scripts/train_kite_model.py --combined")


if __name__ == "__main__":
    main()
