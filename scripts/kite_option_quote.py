"""Show Bank Nifty CE/PE premiums and whether your balance can buy 1 lot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kite_options import capital_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bank Nifty option capital calculator")
    parser.add_argument("--balance", type=float, default=5000, help="Your trading balance INR")
    parser.add_argument(
        "--strike",
        type=float,
        action="append",
        dest="strikes",
        help="Strike to check (repeatable). Default: ATM +/- 200, ATM+800",
    )
    args = parser.parse_args()

    report = capital_report(balance_inr=args.balance, strikes=args.strikes)

    print("=" * 60)
    print("BANK NIFTY OPTIONS — CAPITAL CHECK")
    print("=" * 60)
    print(f"Future (proxy spot): {report['fut_symbol']} @ {report['spot_approx']:,.2f}")
    print(f"ATM strike          : {report['atm_strike']:,.0f}")
    print(f"Nearest expiry      : {report['expiry']}")
    print(f"Lot size            : {report['lot_size']}")
    print(f"Your balance        : Rs {report['balance_inr']:,.0f}")
    print()
    print("Premium = cost to BUY 1 lot (no margin needed for buying)")
    print("-" * 60)
    print(f"{'Symbol':<22} {'Type':<4} {'Strike':>7} {'LTP':>8} {'1-lot cost':>12} {'$':>6}")
    print("-" * 60)

    for q in sorted(report["quotes"], key=lambda x: (x.strike, x.option_type)):
        ok = "YES" if q.cost_inr <= report["balance_inr"] else "no"
        print(
            f"{q.tradingsymbol:<22} {q.option_type:<4} {q.strike:>7.0f} "
            f"{q.ltp:>8.2f} {q.cost_inr:>11,.0f} {ok:>6}  ({q.moneyness})"
        )

    print()
    buy_ce = report["directional_atm"]["BUY_signal"]
    sell_pe = report["directional_atm"]["SELL_signal"]
    if buy_ce:
        print(f"Model BUY  -> buy {buy_ce.tradingsymbol} (~Rs {buy_ce.cost_inr:,.0f})")
    if sell_pe:
        print(f"Model SELL -> buy {sell_pe.tradingsymbol} (~Rs {sell_pe.cost_inr:,.0f})")
    print()
    print("Note: For directional trades pick CE *or* PE, not both.")
    print("      Selling/writing options needs Rs 1L+ margin — buy only with small capital.")


if __name__ == "__main__":
    main()
