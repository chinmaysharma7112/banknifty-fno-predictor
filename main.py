"""Bank Nifty FNO 2-minute predictor — 80% mode CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import MERGED_DIR, SAMPLE_DIR, TRADING
from scripts.generate_sample_data import generate_sample_data
from src.drive_loader import DEFAULT_DRIVE_MINUTE_DIR
from src.aeron7_loader import fetch_aeron7
from src.merge_data import merge_all
from src.fetch_public_data import PUBLIC_DIR as FETCH_PUBLIC_DIR, fetch_all_public
from src.live_predict import (
    DEFAULT_MERGED,
    DEFAULT_MODEL_PATH,
    format_live_report,
    predict_live,
    train_live_model,
)
from src.pipeline import format_report, walk_forward

PUBLIC_DATA_DEFAULT = FETCH_PUBLIC_DIR / "combined_fno_1min.csv"
MERGED_DATA_DEFAULT = MERGED_DIR / "combined_fno_1min.csv"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bank Nifty FNO 2-min walk-forward backtest (80% mode)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(MERGED_DATA_DEFAULT),
        help="Path to CSV file or directory of per-symbol CSVs",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download public data from Yahoo Finance before running",
    )
    parser.add_argument(
        "--merged",
        action="store_true",
        help="Build merged sheet: Dropbox BANKNIFTY + aeron7 bank stocks (2012-2023)",
    )
    parser.add_argument(
        "--aeron7",
        action="store_true",
        help="Load 1-min from aeron7 GitHub (Bank Nifty + banks)",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=list(range(2013, 2024)),
        help="Years for merged/aeron7 data (default: 2013-2023)",
    )
    parser.add_argument(
        "--fetch-days",
        type=int,
        default=7,
        help="Days of public data to download (max 7 for 1-minute)",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate synthetic sample data before running",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=120,
        help="Days of sample data to generate (with --generate-sample)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=TRADING["confidence_threshold"],
        help="Minimum confidence for trade (default: 0.85)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Live mode: predict next 2 min on fresh Yahoo data (no broker auth)",
    )
    parser.add_argument(
        "--train-live-model",
        action="store_true",
        help="Train and save model for --live (uses historical merged CSV)",
    )
    parser.add_argument(
        "--watch",
        type=int,
        default=0,
        metavar="SECONDS",
        help="With --live: re-predict every N seconds",
    )
    parser.add_argument(
        "--monitor",
        action="store_true",
        help="Watch live until market close; alert on BUY/SELL (80%% mode)",
    )
    parser.add_argument(
        "--kite-login",
        action="store_true",
        help="Run daily Zerodha Kite Connect login",
    )
    args = parser.parse_args()

    if args.kite_login:
        import subprocess

        subprocess.run(
            [sys.executable, str(Path(__file__).parent / "scripts" / "kite_login.py")],
            check=False,
        )
        return

    if args.monitor:
        import subprocess

        cmd = [sys.executable, str(Path(__file__).parent / "scripts" / "live_monitor.py")]
        if args.train_live_model:
            cmd.append("--train")
        if args.confidence != TRADING["confidence_threshold"]:
            cmd.extend(["--confidence", str(args.confidence)])
        subprocess.run(cmd, check=False)
        return

    if args.live or args.train_live_model:
        merged_path = Path(args.data) if Path(args.data).exists() else DEFAULT_MERGED
        model_path = DEFAULT_MODEL_PATH
        if args.train_live_model or not model_path.exists():
            print("Training live model on historical data...")
            train_live_model(merged_path=merged_path, model_path=model_path)
        if args.train_live_model and not args.live:
            print(f"\nModel ready at {model_path}. Run: python main.py --live")
            return

        def run_live() -> None:
            signal = predict_live(
                model_path=model_path,
                confidence=args.confidence,
                fetch_days=args.fetch_days,
            )
            print(format_live_report(signal))

        if args.watch > 0:
            import time

            print(f"Live watch every {args.watch}s (Ctrl+C to stop)\n")
            while True:
                try:
                    run_live()
                    print()
                    time.sleep(args.watch)
                except KeyboardInterrupt:
                    print("\nStopped.")
                    break
        else:
            run_live()
        return

    data_path = Path(args.data)

    if args.merged:
        print("Merging Dropbox BANKNIFTY + aeron7 bank stocks...")
        data_path, _ = merge_all(years=args.years, drive_root=DEFAULT_DRIVE_MINUTE_DIR)
    elif args.aeron7:
        print("Loading aeron7 GitHub intraday data (Bank Nifty + banks)...")
        data_path = fetch_aeron7(years=args.years)
    elif args.fetch:
        print("Downloading public market data (Yahoo Finance)...")
        data_path = fetch_all_public(days=args.fetch_days)
    elif args.generate_sample:
        print("Generating sample FNO data...")
        data_path = generate_sample_data(days=args.days)
    elif not data_path.exists():
        print("No local data found — fetching public data automatically...")
        data_path = fetch_all_public(days=args.fetch_days)

    print(f"Running walk-forward backtest on: {data_path}")
    print(f"Confidence threshold: {args.confidence:.0%}")
    print()

    result, folds = walk_forward(data_path, confidence=args.confidence)
    print(format_report(result, folds))

    if result.summary.get("trades", 0) > 0:
        out_dir = Path("output")
        out_dir.mkdir(exist_ok=True)
        result.trades.to_csv(out_dir / "trades.csv")
        result.daily.to_csv(out_dir / "daily.csv", index=False)
        folds.to_csv(out_dir / "folds.csv", index=False)
        print(f"\nDetailed output saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
