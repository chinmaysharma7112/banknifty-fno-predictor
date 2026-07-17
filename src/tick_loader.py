"""Load external Bank Nifty 1-minute CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import TARGET_SYMBOL

DEFAULT_TICK_CSV = Path(r"C:\Users\chinm\Downloads\banknifty_tick_ten.csv")
DEFAULT_BNF_1M_CSV = Path(r"C:\Users\chinm\Downloads\bank-nifty-1m-data.csv")

# External BNF sources checked in order; existing rows are never overwritten.
EXTERNAL_BNF_CSVS: list[Path] = [DEFAULT_TICK_CSV, DEFAULT_BNF_1M_CSV]


def _normalize_columns(raw: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower(): c for c in raw.columns}
    mapping = {}
    for want in ("open", "high", "low", "close", "volume", "oi", "date", "time"):
        if want in cols:
            mapping[cols[want]] = want
    return raw.rename(columns=mapping)


def parse_bnf_csv(path: Path, pipeline_symbol: str = TARGET_SYMBOL) -> pd.DataFrame:
    """Parse Bank Nifty minute CSV (multiple formats) into pipeline schema."""
    raw = pd.read_csv(path)
    if raw.empty:
        return pd.DataFrame()

    raw = _normalize_columns(raw)

    if "datetime" in raw.columns or "timestamp" in raw.columns:
        time_col = "datetime" if "datetime" in raw.columns else "timestamp"
        ts = pd.to_datetime(raw[time_col], utc=False)
    elif {"date", "time"}.issubset(raw.columns):
        ts = pd.to_datetime(raw["date"].astype(str) + " " + raw["time"].astype(str), dayfirst=True)
    else:
        raise ValueError(f"Unrecognized timestamp columns in {path}: {list(raw.columns)}")

    if hasattr(ts.dt, "tz") and ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)

    minutes = ts.dt.hour * 60 + ts.dt.minute
    mask = (minutes >= 9 * 60 + 15) & (minutes <= 15 * 60 + 30)

    close = pd.to_numeric(raw["close"], errors="coerce")
    spread = close * 0.0002

    vol = pd.to_numeric(raw["volume"], errors="coerce").fillna(0) if "volume" in raw.columns else 0
    oi = pd.to_numeric(raw["oi"], errors="coerce") if "oi" in raw.columns else pd.NA

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": pipeline_symbol,
            "open": pd.to_numeric(raw["open"], errors="coerce"),
            "high": pd.to_numeric(raw["high"], errors="coerce"),
            "low": pd.to_numeric(raw["low"], errors="coerce"),
            "close": close,
            "volume": vol,
            "oi": oi,
            "iv": pd.NA,
            "bid": close - spread / 2,
            "ask": close + spread / 2,
            "spot": close,
        }
    )
    return out.loc[mask].dropna(subset=["timestamp", "close"]).sort_values("timestamp")


# Backward-compatible alias
parse_tick_csv = parse_bnf_csv


def _append_new_bnf_rows(existing: pd.DataFrame, new_rows: pd.DataFrame, label: str) -> pd.DataFrame:
    if new_rows.empty:
        print(f"  {label}: nothing new to add.")
        return existing

    keys = existing[["timestamp", "symbol"]].drop_duplicates()
    new_rows = new_rows.merge(keys, on=["timestamp", "symbol"], how="left", indicator=True)
    new_rows = new_rows.loc[new_rows["_merge"] == "left_only"].drop(columns="_merge")

    if new_rows.empty:
        print(f"  {label}: all rows already in merged file.")
        return existing

    combined = pd.concat([existing, new_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="first")
    combined = combined.sort_values(["timestamp", "symbol"])
    print(f"  {label}: +{len(new_rows):,} new BANKNIFTY rows")
    return combined


def merge_external_bnf_into_existing(
    existing_path: Path,
    sources: list[Path] | None = None,
    output_path: Path | None = None,
) -> Path:
    """
    Add Bank Nifty rows from external CSVs only where timestamp+symbol not present.
    Keeps existing Dropbox/aeron7/tick rows on overlap.
    """
    sources = sources or EXTERNAL_BNF_CSVS
    existing = pd.read_csv(existing_path)
    existing["timestamp"] = pd.to_datetime(existing["timestamp"])

    for src in sources:
        src = Path(src)
        if not src.exists():
            print(f"External BNF file not found: {src}")
            continue

        print(f"Loading Bank Nifty from {src.name}...")
        rows = parse_bnf_csv(src)
        if rows.empty:
            print(f"  No rows parsed from {src.name}.")
            continue

        print(
            f"  Parsed {len(rows):,} rows "
            f"({rows['timestamp'].min().date()} .. {rows['timestamp'].max().date()})",
            flush=True,
        )
        existing = _append_new_bnf_rows(existing, rows, src.name)

    out = output_path or existing_path
    existing.to_csv(out, index=False)
    print(f"Merged total: {len(existing):,} rows | Saved: {out}")
    return out


def merge_tick_into_existing(
    existing_path: Path,
    tick_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Add Bank Nifty rows from a single external CSV."""
    tick_path = Path(tick_path or DEFAULT_TICK_CSV)
    return merge_external_bnf_into_existing(
        existing_path,
        sources=[tick_path],
        output_path=output_path,
    )
