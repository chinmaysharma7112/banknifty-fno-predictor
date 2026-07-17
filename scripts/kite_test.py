"""Quick test: fetch BANKNIFTY FUT 1m from Kite."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kite_client import fetch_kite_live, find_banknifty_fut_token, get_kite


def main() -> None:
    kite = get_kite()
    sym, token = find_banknifty_fut_token(kite)
    print(f"Bank Nifty future: {sym} (token {token})")

    df, fut_sym = fetch_kite_live(days=2)
    bnf = df.loc[df["symbol"] == "BANKNIFTY_FUT"].tail(5)
    print(f"\nContract: {fut_sym}")
    print("\nLast 5 BNF FUT 1m bars:")
    print(bnf[["timestamp", "close", "volume"]].to_string(index=False))
    print(f"\nTotal rows: {len(df):,} -> data/kite/live_1min.csv")


if __name__ == "__main__":
    main()
