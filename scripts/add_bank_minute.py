"""Add one or more user bank minute CSVs to the merged dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bank_extend import DEFAULT_MERGED
from src.user_bank_loader import merge_user_bank_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge user *_minute.csv bank files into combined_fno_1min.csv"
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Paths to bank CSV files (e.g. FEDERALBNK_minute.csv)",
    )
    parser.add_argument(
        "--merged",
        type=str,
        default=str(DEFAULT_MERGED),
        help="Merged CSV path (default: data/merged/combined_fno_1min.csv)",
    )
    args = parser.parse_args()
    merge_user_bank_files(args.files, Path(args.merged))


if __name__ == "__main__":
    main()
