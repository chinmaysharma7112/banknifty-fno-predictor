"""Query recorded Parquet via DuckDB when available, else pandas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import RECORD_DIR

try:
    import duckdb

    _DUCK = True
except Exception:  # noqa: BLE001
    _DUCK = False


def duckdb_available() -> bool:
    return _DUCK


def query_parquet(sql: str, root: Path | None = None) -> pd.DataFrame:
    """
    Run SQL against data/record.
    With DuckDB: views `ticks` and `chain` from globs.
    Without: loads all ticks_*.parquet and returns the frame (LIMIT honored loosely).
    """
    root = Path(root or RECORD_DIR)
    root.mkdir(parents=True, exist_ok=True)
    if _DUCK:
        con = duckdb.connect()
        tick_glob = (root / "ticks_*.parquet").as_posix()
        chain_glob = (root / "chain_*.parquet").as_posix()
        if list(root.glob("ticks_*.parquet")):
            con.execute(f"CREATE OR REPLACE VIEW ticks AS SELECT * FROM read_parquet('{tick_glob}')")
        if list(root.glob("chain_*.parquet")):
            con.execute(f"CREATE OR REPLACE VIEW chain AS SELECT * FROM read_parquet('{chain_glob}')")
        return con.execute(sql).df()

    frames = [pd.read_parquet(p) for p in sorted(root.glob("ticks_*.parquet"))]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    sql_u = sql.upper()
    if "LIMIT" in sql_u:
        try:
            n = int(sql_u.split("LIMIT")[-1].strip().split()[0])
            return df.tail(n)
        except Exception:  # noqa: BLE001
            return df
    return df


def load_ticks(day: str | None = None, root: Path | None = None) -> pd.DataFrame:
    root = Path(root or RECORD_DIR)
    if day:
        path = root / f"ticks_{day}.parquet"
        if not path.exists():
            return pd.DataFrame()
        if _DUCK:
            return duckdb.connect().execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
        return pd.read_parquet(path)
    if _DUCK and list(root.glob("ticks_*.parquet")):
        return query_parquet("SELECT * FROM ticks", root=root)
    frames = [pd.read_parquet(p) for p in sorted(root.glob("ticks_*.parquet"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
