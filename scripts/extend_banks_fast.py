"""Fast bank extension: local aeron7 + Yahoo recent (no large downloads)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bank_extend import DEFAULT_MERGED, extend_banks_fast


def main() -> None:
    parser = argparse.ArgumentParser(description="Extend bank 1-min data (fast)")
    parser.add_argument("--merged", type=str, default=str(DEFAULT_MERGED))
    parser.add_argument("--yahoo-days", type=int, default=7)
    parser.add_argument("--no-aeron7", action="store_true")
    parser.add_argument("--no-yahoo", action="store_true")
    args = parser.parse_args()

    extend_banks_fast(
        merged_path=Path(args.merged),
        yahoo_days=args.yahoo_days,
        use_aeron7=not args.no_aeron7,
        use_yahoo=not args.no_yahoo,
    )


if __name__ == "__main__":
    main()
