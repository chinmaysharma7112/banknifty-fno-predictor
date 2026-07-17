#!/usr/bin/env python3
"""Query recorded ticks/chain Parquet (DuckDB if installed, else pandas)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.duckdb_query import duckdb_available, load_ticks, query_parquet  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql", default="SELECT symbol, count(*) AS n FROM ticks GROUP BY 1 ORDER BY n DESC LIMIT 20")
    ap.add_argument("--day", default="", help="Load single ticks_YYYY-MM-DD.parquet")
    args = ap.parse_args()
    print("backend=", "duckdb" if duckdb_available() else "pandas")
    if args.day:
        df = load_ticks(args.day)
    else:
        df = query_parquet(args.sql)
    print(df.to_string(index=False) if not df.empty else "(empty)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
