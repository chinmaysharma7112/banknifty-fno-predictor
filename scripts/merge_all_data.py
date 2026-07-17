"""Merge Dropbox BNF + aeron7 banks + Kite (Kite wins conflicts)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.drive_loader import DEFAULT_DRIVE_MINUTE_DIR
from src.merge_data import merge_all, merge_kite_only_overlay
from src.tick_loader import DEFAULT_BNF_1M_CSV


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge all sources; Kite overwrites on timestamp+symbol conflicts"
    )
    parser.add_argument(
        "--kite-overlay-only",
        action="store_true",
        help="Fast: overlay Kite onto existing combined_fno_1min.csv (no re-download)",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=list(range(2012, 2024)),
        help="Years to include for Dropbox/aeron7 (default: 2012-2023)",
    )
    parser.add_argument(
        "--no-clone",
        action="store_true",
        help="Skip aeron7 git clone; use existing repo only",
    )
    parser.add_argument(
        "--drive",
        type=str,
        default=str(DEFAULT_DRIVE_MINUTE_DIR),
        help="Path to downloaded Google Drive minute CSV folder",
    )
    parser.add_argument("--tick", type=str, default="", help="Optional extra BNF minute CSV")
    parser.add_argument(
        "--bnf-1m",
        type=str,
        default=str(DEFAULT_BNF_1M_CSV),
        help="Path to bank-nifty-1m-data.csv",
    )
    parser.add_argument(
        "--kite",
        type=str,
        default="",
        help="Kite 1-min CSV (default: data/kite/history_max_1min.csv)",
    )
    parser.add_argument("--skip-kite", action="store_true", help="Do not overlay Kite")
    parser.add_argument(
        "--run-backtest",
        action="store_true",
        help="Run walk-forward backtest after merge",
    )
    args = parser.parse_args()

    kite = Path(args.kite) if args.kite else None

    if args.kite_overlay_only:
        path, stats = merge_kite_only_overlay(kite_csv=kite)
    else:
        extra_tick = Path(args.tick) if args.tick else None
        path, stats = merge_all(
            years=args.years,
            clone_aeron7=not args.no_clone,
            drive_root=Path(args.drive) if args.drive else None,
            tick_csv=extra_tick or (Path(args.bnf_1m) if args.bnf_1m else None),
            kite_csv=kite,
            skip_kite=args.skip_kite,
        )

    if args.run_backtest:
        from src.pipeline import format_report, walk_forward

        print("\nRunning walk-forward backtest on merged data...")
        result, folds = walk_forward(path)
        print(format_report(result, folds))

    if not stats.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
