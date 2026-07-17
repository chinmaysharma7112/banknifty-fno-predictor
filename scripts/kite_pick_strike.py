"""Show which CE/PE strike the model picks from the full chain."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.strike_selector import format_strike_table, pick_best_strike
from src.live_predict import DEFAULT_MODEL_PATH, predict_live


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick best Bank Nifty CE/PE strike")
    parser.add_argument("--balance", type=float, default=5000)
    parser.add_argument("--confidence", type=float, default=0.85)
    parser.add_argument("--buy", action="store_true", help="Force BUY CE pick")
    parser.add_argument("--sell", action="store_true", help="Force SELL PE pick")
    parser.add_argument("--live", action="store_true", help="Use live model signal")
    args = parser.parse_args()

    if args.live:
        if not DEFAULT_MODEL_PATH.exists():
            print("No model — run train first")
            sys.exit(1)
        sig = predict_live(quiet=True)
        pred_up = sig.pred_up
        conf = sig.confidence
        print(format_strike_table(pred_up, conf, args.balance))
        return

    pred_up = 0 if args.sell else 1
    conf = args.confidence
    print(format_strike_table(pred_up, conf, args.balance))
    meta = pick_best_strike(pred_up, conf, balance_inr=args.balance)
    if meta.get("recommended_option"):
        print(f"\nZerodha search: {meta['recommended_option']}")


if __name__ == "__main__":
    main()
