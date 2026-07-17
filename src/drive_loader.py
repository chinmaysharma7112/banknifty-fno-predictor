"""Load 1-minute CSVs from debaonline4u Google Drive download."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import TARGET_SYMBOL

# Drive filename -> pipeline symbol (only NEW banks — core 5 overlap aeron7/dropbox)
DRIVE_NEW_BANKS: dict[str, str] = {
    "INDUSINDBK": "INDUSINDBK_FUT",
    "FEDERALBNK": "FEDERALBNK_FUT",
    "PNB": "PNB_FUT",
    "IDFCFIRSTB": "IDFCFIRSTB_FUT",
    "BANDHANBNK": "BANDHANBNK_FUT",
    "AUBANK": "AUBANK_FUT",
    "MAHABANK": "MAHABANK_FUT",
    "CANBK": "CANBK_FUT",          # Canara Bank (~2.34% index weight)
    "YESBANK": "YESBANK_FUT",      # Yes Bank (~1.61% index weight)
}

# Already in merged dataset — skip to avoid duplicate rows
DRIVE_SKIP_OVERLAP = {
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "KOTAKBANK",
    "AXISBANK",
}

DEFAULT_DRIVE_MINUTE_DIR = Path(
    r"C:\Users\chinm\Downloads\minutedata\minute"
)


def parse_drive_csv(path: Path, pipeline_symbol: str) -> pd.DataFrame:
    """Parse one drive minute CSV into pipeline schema."""
    raw = pd.read_csv(path)
    if raw.empty or "date" not in raw.columns:
        return pd.DataFrame()

    ts = pd.to_datetime(raw["date"], utc=False)
    if hasattr(ts.dt, "tz") and ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)

    minutes = ts.dt.hour * 60 + ts.dt.minute
    mask = (minutes >= 9 * 60 + 15) & (minutes <= 15 * 60 + 30)

    close = pd.to_numeric(raw["close"], errors="coerce")
    spread = close * 0.0002

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": pipeline_symbol,
            "open": pd.to_numeric(raw["open"], errors="coerce"),
            "high": pd.to_numeric(raw["high"], errors="coerce"),
            "low": pd.to_numeric(raw["low"], errors="coerce"),
            "close": close,
            "volume": pd.to_numeric(raw.get("volume", 0), errors="coerce").fillna(0),
            "oi": pd.NA,
            "iv": pd.NA,
            "bid": close - spread / 2,
            "ask": close + spread / 2,
            "spot": close,
        }
    )
    return out.loc[mask].dropna(subset=["timestamp", "close"]).sort_values("timestamp")


def load_drive_new_banks(
    root: str | Path | None = None,
    symbols: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load only new bank symbols from drive (skip overlapping core 5)."""
    root = Path(root or DEFAULT_DRIVE_MINUTE_DIR)
    if not root.exists():
        raise FileNotFoundError(f"Drive minute folder not found: {root}")

    mapping = symbols or DRIVE_NEW_BANKS
    frames: list[pd.DataFrame] = []

    for file_sym, pipeline_sym in mapping.items():
        path = root / f"{file_sym}.csv"
        if not path.exists():
            print(f"  Drive: {file_sym} not found, skipping")
            continue
        df = parse_drive_csv(path, pipeline_sym)
        if df.empty:
            continue
        frames.append(df)
        print(
            f"  Drive +{pipeline_sym}: {len(df):,} rows "
            f"({df['timestamp'].min().date()} .. {df['timestamp'].max().date()})",
            flush=True,
        )

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(subset=["timestamp", "symbol"], keep="last").sort_values(
        ["timestamp", "symbol"]
    )


def merge_drive_into_existing(
    existing_path: Path,
    drive_root: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """
    Add drive-only new banks to existing merged CSV.
    Does not duplicate core 5 banks or BANKNIFTY already present.
    """
    existing = pd.read_csv(existing_path)
    existing["timestamp"] = pd.to_datetime(existing["timestamp"])

    print("Loading new banks from Google Drive minute data...")
    new_rows = load_drive_new_banks(drive_root)

    if new_rows.empty:
        print("No new drive rows to add.")
        return existing_path

    # Anti-join: only timestamps+symbols not already present
    keys = existing[["timestamp", "symbol"]].drop_duplicates()
    new_rows = new_rows.merge(keys, on=["timestamp", "symbol"], how="left", indicator=True)
    new_rows = new_rows.loc[new_rows["_merge"] == "left_only"].drop(columns="_merge")

    combined = pd.concat([existing, new_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="first")
    combined = combined.sort_values(["timestamp", "symbol"])

    out = output_path or existing_path
    combined.to_csv(out, index=False)
    print(f"Merged total: {len(combined):,} rows (+{len(new_rows):,} new from drive)")
    print(f"Saved: {out}")
    return out
