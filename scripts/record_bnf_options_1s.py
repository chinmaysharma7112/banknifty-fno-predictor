"""
Record BankNifty FUT + all CE/PE at 1-second interval from live Kite WebSocket.

Examples:
  python scripts/kite_login.py
  python scripts/record_bnf_options_1s.py
  python scripts/record_bnf_options_1s.py --all-expiries
  python scripts/record_bnf_options_1s.py --max-expiries 3 --strike-band 40
  python scripts/record_bnf_options_1s.py --max-seconds 60   # smoke test

Output (gitignored):
  data/kite/options/1s/YYYY-MM-DD/
    instruments.csv
    part_HHMMSS_N.parquet   # rolling flushes
    bnf_cepe_1s.parquet     # merged CE/PE at stop
    bnf_fut_1s.parquet      # merged FUT at stop
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import OPTION_1S_RECORD
from src.option_1s_recorder import Option1sRecorder


def main() -> int:
    p = argparse.ArgumentParser(
        description="Save BankNifty FUT + CE/PE 1s bars from live Kite ticks"
    )
    p.add_argument(
        "--max-expiries",
        type=int,
        default=OPTION_1S_RECORD["max_expiries"],
        help="Nearest N expiries (default 1). Ignored with --all-expiries.",
    )
    p.add_argument(
        "--all-expiries",
        action="store_true",
        help="Subscribe every listed BANKNIFTY CE/PE expiry",
    )
    p.add_argument(
        "--strike-band",
        type=int,
        default=OPTION_1S_RECORD.get("strike_band"),
        help="ATM ± N strikes only (strike step 100). Default: full chain",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=float(OPTION_1S_RECORD["interval_seconds"]),
        help="Bar interval in seconds (default 1)",
    )
    p.add_argument(
        "--flush-seconds",
        type=float,
        default=float(OPTION_1S_RECORD["flush_seconds"]),
        help="Parquet part flush cadence",
    )
    p.add_argument(
        "--mode",
        choices=("ltp", "quote", "full"),
        default=str(OPTION_1S_RECORD["ws_mode"]),
        help="KiteTicker mode (ltp recommended for full chain)",
    )
    p.add_argument(
        "--no-forward-fill",
        action="store_true",
        help="Skip symbols with no tick in that second",
    )
    p.add_argument(
        "--no-fut",
        action="store_true",
        help="Do not record BANKNIFTY FUT",
    )
    p.add_argument(
        "--no-stop-at-close",
        action="store_true",
        help="Keep running after 15:30",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Stop after N seconds (smoke test)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override output root (default data/kite/options/1s)",
    )
    args = p.parse_args()

    max_expiries = None if args.all_expiries else args.max_expiries
    rec = Option1sRecorder(
        interval_seconds=args.interval,
        max_expiries=max_expiries,
        flush_seconds=args.flush_seconds,
        forward_fill=not args.no_forward_fill,
        ws_mode=args.mode,
        include_fut=not args.no_fut,
        strike_band=args.strike_band,
        stop_at_close=not args.no_stop_at_close,
        out_dir=args.out_dir,
    )
    rec.run(max_seconds=args.max_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
