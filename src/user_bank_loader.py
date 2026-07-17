"""Load user-provided bank minute CSVs (e.g. AXISBANK_minute.csv)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from config import TARGET_SYMBOL

DEFAULT_DOWNLOADS = Path(r"C:\Users\chinm\Downloads")

# NSE ticker -> pipeline symbol
NSE_TO_PIPELINE: dict[str, str] = {
    "BANKNIFTY": TARGET_SYMBOL,
    "HDFCBANK": "HDFCBANK_FUT",
    "ICICIBANK": "ICICIBANK_FUT",
    "SBIN": "SBIN_FUT",
    "KOTAKBANK": "KOTAKBANK_FUT",
    "AXISBANK": "AXISBANK_FUT",
    "PNB": "PNB_FUT",
    "CANBK": "CANBK_FUT",
    "FEDERALBNK": "FEDERALBNK_FUT",
    "YESBANK": "YESBANK_FUT",
    "AUBANK": "AUBANK_FUT",
    "INDUSINDBK": "INDUSINDBK_FUT",
    "IDFCFIRSTB": "IDFCFIRSTB_FUT",
    "BANDHANBNK": "BANDHANBNK_FUT",
    "MAHABANK": "MAHABANK_FUT",
    "BANKBARODA": "BANKBARODA_FUT",
}


def ticker_from_filename(path: Path) -> str | None:
    """Extract NSE ticker from e.g. AXISBANK_minute.csv or AUBANK__EQ__NSE__NSE__MINUTE.csv."""
    stem = path.stem.upper()
    m = re.match(r"^([A-Z0-9&]+)_MINUTE$", stem)
    if m:
        return m.group(1)
    m = re.match(r"^([A-Z0-9&]+)__EQ__", stem)
    if m:
        return m.group(1)
    if stem in NSE_TO_PIPELINE:
        return stem
    return None


def parse_user_bank_csv(path: Path, pipeline_symbol: str) -> pd.DataFrame:
    """Parse user minute CSV (date,open,high,low,close,volume) into pipeline schema."""
    raw = pd.read_csv(path)
    if raw.empty:
        return pd.DataFrame()

    time_col = next(
        (c for c in raw.columns if c.lower() in ("date", "datetime", "timestamp")),
        None,
    )
    if not time_col:
        raise ValueError(f"No date/datetime column in {path}")

    ts = pd.to_datetime(raw[time_col], utc=False)
    if hasattr(ts.dt, "tz") and ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)

    minutes = ts.dt.hour * 60 + ts.dt.minute
    mask = (minutes >= 9 * 60 + 15) & (minutes <= 15 * 60 + 30)

    close = pd.to_numeric(raw["close"], errors="coerce")
    spread = close * 0.0002
    vol = pd.to_numeric(raw["volume"], errors="coerce").fillna(0) if "volume" in raw.columns else 0

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": pipeline_symbol,
            "open": pd.to_numeric(raw["open"], errors="coerce"),
            "high": pd.to_numeric(raw["high"], errors="coerce"),
            "low": pd.to_numeric(raw["low"], errors="coerce"),
            "close": close,
            "volume": vol,
            "oi": pd.NA,
            "iv": pd.NA,
            "bid": close - spread / 2,
            "ask": close + spread / 2,
            "spot": close,
        }
    )
    return out.loc[mask].dropna(subset=["timestamp", "close"]).sort_values("timestamp")


def merge_user_bank_file(
    csv_path: Path | str,
    existing_path: Path | str,
    nse_ticker: str | None = None,
    output_path: Path | str | None = None,
) -> Path:
    """Add rows from one user bank CSV where timestamp+symbol not already present."""
    csv_path = Path(csv_path)
    existing_path = Path(existing_path)

    ticker = (nse_ticker or ticker_from_filename(csv_path) or "").upper()
    pipeline_sym = NSE_TO_PIPELINE.get(ticker)
    if not pipeline_sym:
        raise ValueError(f"Unknown bank ticker '{ticker}' from {csv_path.name}")

    existing = pd.read_csv(existing_path)
    existing["timestamp"] = pd.to_datetime(existing["timestamp"])

    print(f"Loading {ticker} from {csv_path.name} -> {pipeline_sym}...")
    rows = parse_user_bank_csv(csv_path, pipeline_sym)
    if rows.empty:
        print("No rows parsed.")
        return existing_path

    print(
        f"  Parsed {len(rows):,} rows "
        f"({rows['timestamp'].min().date()} .. {rows['timestamp'].max().date()})",
        flush=True,
    )

    keys = existing[["timestamp", "symbol"]].drop_duplicates()
    rows = rows.merge(keys, on=["timestamp", "symbol"], how="left", indicator=True)
    rows = rows.loc[rows["_merge"] == "left_only"].drop(columns="_merge")

    if rows.empty:
        print("All rows already in merged file.")
        return existing_path

    combined = pd.concat([existing, rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="first")
    combined = combined.sort_values(["timestamp", "symbol"])

    out = Path(output_path or existing_path)
    combined.to_csv(out, index=False)
    print(f"Merged total: {len(combined):,} rows (+{len(rows):,} new for {pipeline_sym})")
    print(f"Saved: {out}")
    return out


def merge_user_bank_files(
    csv_paths: list[Path | str],
    existing_path: Path | str,
    output_path: Path | str | None = None,
) -> Path:
    """Merge multiple user bank CSVs in one pass (faster than repeated full saves)."""
    existing_path = Path(existing_path)
    existing = pd.read_csv(existing_path)
    existing["timestamp"] = pd.to_datetime(existing["timestamp"])
    keys = existing[["timestamp", "symbol"]].drop_duplicates()
    total_new = 0

    for csv_path in csv_paths:
        csv_path = Path(csv_path)
        if not csv_path.exists():
            print(f"Skip missing: {csv_path}")
            continue

        ticker = ticker_from_filename(csv_path) or ""
        pipeline_sym = NSE_TO_PIPELINE.get(ticker)
        if not pipeline_sym:
            print(f"Skip unknown ticker: {csv_path.name}")
            continue

        print(f"Loading {ticker} from {csv_path.name} -> {pipeline_sym}...")
        rows = parse_user_bank_csv(csv_path, pipeline_sym)
        if rows.empty:
            print("  No rows parsed.")
            continue

        print(
            f"  Parsed {len(rows):,} rows "
            f"({rows['timestamp'].min().date()} .. {rows['timestamp'].max().date()})",
            flush=True,
        )
        rows = rows.merge(keys, on=["timestamp", "symbol"], how="left", indicator=True)
        rows = rows.loc[rows["_merge"] == "left_only"].drop(columns="_merge")
        if rows.empty:
            print("  All rows already present.")
            continue

        existing = pd.concat([existing, rows], ignore_index=True)
        keys = existing[["timestamp", "symbol"]].drop_duplicates()
        total_new += len(rows)
        print(f"  +{len(rows):,} new for {pipeline_sym}")

    existing = existing.drop_duplicates(subset=["timestamp", "symbol"], keep="first")
    existing = existing.sort_values(["timestamp", "symbol"])

    out = Path(output_path or existing_path)
    existing.to_csv(out, index=False)
    print(f"\nMerged total: {len(existing):,} rows (+{total_new:,} new across {len(csv_paths)} files)")
    print(f"Saved: {out}")
    return out
