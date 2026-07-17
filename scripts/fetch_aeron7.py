"""Download & convert aeron7 Bank Nifty intraday GitHub dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.aeron7_loader import AERON7_DIR, fetch_aeron7


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Load 1-min Bank Nifty + bank stocks from "
            "github.com/aeron7/nifty-banknifty-intraday-data"
        )
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2023],
        help="Years to download (e.g. --years 2022 2023)",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=str(AERON7_DIR),
        help="Local clone path",
    )
    parser.add_argument(
        "--no-clone",
        action="store_true",
        help="Skip git clone; use existing repo at --repo",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for converted CSV",
    )
    args = parser.parse_args()

    out = Path(args.output) if args.output else None
    path = fetch_aeron7(
        years=args.years,
        clone=not args.no_clone,
        repo_dir=Path(args.repo),
        output_dir=out,
    )
    print(f"\nRun backtest:\n  python main.py --data \"{path}\"")


if __name__ == "__main__":
    main()
