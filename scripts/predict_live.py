"""CLI: train on history, predict on fresh Yahoo live bars (no broker login)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MERGED_DIR, TRADING
from src.live_predict import (
    DEFAULT_MERGED,
    DEFAULT_MODEL_PATH,
    format_live_report,
    predict_live,
    train_live_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live Bank Nifty 2-min forward signal (Yahoo, no auth)"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train model on historical merged CSV and save for live use",
    )
    parser.add_argument(
        "--merged-path",
        type=str,
        default=str(DEFAULT_MERGED),
        help="Historical merged CSV for training",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Where to save/load the live model bundle",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=TRADING["confidence_threshold"],
        help="80%% mode confidence threshold (default 0.85)",
    )
    parser.add_argument(
        "--fetch-days",
        type=int,
        default=7,
        help="Days of live Yahoo 1m data (max 7)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print signal as JSON",
    )
    parser.add_argument(
        "--watch",
        type=int,
        default=0,
        metavar="SECONDS",
        help="Re-fetch and predict every N seconds (0 = once)",
    )
    args = parser.parse_args()

    merged = Path(args.merged_path)
    model = Path(args.model_path)

    if args.train or not model.exists():
        if not merged.exists():
            print(f"Error: merged data not found at {merged}")
            sys.exit(1)
        train_live_model(merged_path=merged, model_path=model)
        if args.train and not args.watch:
            print("\nTraining complete. Run again without --train for live signal.")
            if not args.watch:
                return

    def run_once() -> None:
        signal = predict_live(
            model_path=model,
            confidence=args.confidence,
            fetch_days=args.fetch_days,
        )
        if args.json:
            print(json.dumps(signal.to_dict(), indent=2))
        else:
            print(format_live_report(signal))

    if args.watch > 0:
        print(f"Watching live — refresh every {args.watch}s (Ctrl+C to stop)\n")
        while True:
            try:
                run_once()
                print()
                time.sleep(args.watch)
            except KeyboardInterrupt:
                print("\nStopped.")
                break
    else:
        run_once()


if __name__ == "__main__":
    main()
