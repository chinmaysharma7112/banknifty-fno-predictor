"""CLI to download public Bank Nifty + bank data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fetch_public_data import (
    PUBLIC_DIR,
    fetch_all_public,
    try_fetch_nse_openchart,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download public Bank Nifty + bank data (no broker login)"
    )
    parser.add_argument("--days", type=int, default=7, help="Days of history (default: 7)")
    parser.add_argument(
        "--interval",
        type=str,
        default=None,
        choices=["1m", "5m", "15m", "1h", "1d"],
        help="Bar interval (auto-picked if omitted)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PUBLIC_DIR),
        help="Output directory",
    )
    parser.add_argument(
        "--try-nse",
        action="store_true",
        help="Try NSE openchart first (often empty; Yahoo is fallback)",
    )
    args = parser.parse_args()
    out = Path(args.output)

    path = None
    if args.try_nse:
        print("Trying NSE openchart...")
        path = try_fetch_nse_openchart(days=args.days, output_dir=out)

    if path is None:
        path = fetch_all_public(days=args.days, interval=args.interval, output_dir=out)

    print(f"\nDone. Use with:\n  python main.py --data \"{path}\"")


if __name__ == "__main__":
    main()
