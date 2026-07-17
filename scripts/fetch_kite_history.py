"""Download multi-year 1m history from Kite Connect (chunked)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kite_client import fetch_kite_years, kite_configured


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Bank Nifty + 8 banks 1m history from Kite"
    )
    parser.add_argument(
        "--years",
        type=int,
        default=3,
        help="Years of history (Kite 1m goes back to ~2015; default 3)",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.45,
        help="Seconds between API calls (rate limit)",
    )
    args = parser.parse_args()

    if not kite_configured():
        print("Run: python scripts/kite_login.py first")
        sys.exit(1)

    print("Note: Kite allows 60 days per 1m request — this loops in chunks.")
    print("      Takes ~15-45 min for 3 years x 9 symbols.\n")

    path = fetch_kite_years(years=args.years, pause_sec=args.pause)
    print(f"\nDone: {path}")
    print("Use with merged data or: python scripts/train_kite_model.py")


if __name__ == "__main__":
    main()
