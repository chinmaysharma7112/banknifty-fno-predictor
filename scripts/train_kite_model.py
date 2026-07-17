"""Train model on Kite data (file, live API, or merged+kite)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import KITE_TRAIN
from src.kite_client import DEFAULT_KITE_HISTORY, kite_configured
from src.live_predict import (
    DEFAULT_MERGED,
    DEFAULT_MODEL_PATH,
    train_combined_model,
    train_kite_model,
    train_kite_model_from_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train live model on Kite data")
    parser.add_argument(
        "--from-file",
        action="store_true",
        help="Train on data/kite/history_3y_1min.csv (default if file exists)",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Train on merged history (old) + Kite 3y file (recent)",
    )
    parser.add_argument("--days", type=int, default=KITE_TRAIN["days"])
    parser.add_argument("--history-path", type=str, default=str(DEFAULT_KITE_HISTORY))
    parser.add_argument("--merged-path", type=str, default=str(DEFAULT_MERGED))
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument(
        "--with-options",
        action="store_true",
        help="Fetch ATM CE/PE history and merge before training",
    )
    parser.add_argument(
        "--option-days",
        type=int,
        default=KITE_TRAIN.get("option_history_days", 60),
    )
    args = parser.parse_args()

    model = Path(args.model_path)
    history = Path(args.history_path)

    if args.with_options and history.exists() and kite_configured():
        from datetime import datetime, timedelta

        import pandas as pd

        from src.kite_client import get_kite
        from src.kite_options import fetch_atm_options_rolling, merge_option_history_into

        print("Fetching ATM CE/PE history before training...")
        bnf_df = pd.read_csv(history, parse_dates=["timestamp"])
        end = datetime.now()
        start = end - timedelta(days=args.option_days)
        kite = get_kite()
        opt_df = fetch_atm_options_rolling(kite, bnf_df, start, end)
        if not opt_df.empty:
            merge_option_history_into(str(history), opt_df)
        print()

    if args.combined:
        train_combined_model(
            merged_path=Path(args.merged_path),
            kite_history_path=history,
            model_path=model,
        )
    elif args.from_file or history.exists():
        train_kite_model_from_file(history_path=history, model_path=model)
    else:
        train_kite_model(model_path=model, days=args.days)

    print("\nDone. Run: python -u scripts/live_monitor.py")


if __name__ == "__main__":
    main()
