"""Refresh USDINR + FII/DII daily caches for the daily catalyst layer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fii_dii import FII_DII_CACHE, fetch_fii_dii
from src.usdinr import USDINR_CACHE, fetch_usdinr


def main() -> None:
    print("Fetching USDINR …")
    u = fetch_usdinr()
    if u.empty:
        print(f"  WARN: empty USDINR (cache={USDINR_CACHE})")
    else:
        print(f"  USDINR rows={len(u)} {u['date'].min().date()} -> {u['date'].max().date()}")
        print(f"  wrote {USDINR_CACHE}")

    print("Fetching FII/DII …")
    f = fetch_fii_dii()
    if f.empty:
        print(f"  WARN: empty FII/DII (cache={FII_DII_CACHE})")
    else:
        print(f"  FII/DII rows={len(f)} {f['date'].min().date()} -> {f['date'].max().date()}")
        print(f"  wrote {FII_DII_CACHE}")


if __name__ == "__main__":
    main()
