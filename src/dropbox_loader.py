"""Load Trading Tuitions Dropbox intraday 1-min data (NIFTY + BANKNIFTY)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DATA_DIR, PUBLIC_DIR, TARGET_SYMBOL

DROPBOX_DIR = DATA_DIR / "dropbox-intraday" / "Intraday 1 Min Data"
DROPBOX_ZIP_URL = (
    "https://www.dropbox.com/scl/fi/6u905yrr765taabwntf24/"
    "Intraday-1-Min-Data.zip?rlkey=j8jyitx5yc86hv4m1vehpo1mh&dl=1"
)

COLUMNS = ["symbol_raw", "date", "time", "open", "high", "low", "close", "volume", "oi"]


def _parse_file(path: Path, pipeline_symbol: str) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, names=COLUMNS, on_bad_lines="skip")
    if raw.empty:
        return raw

    ts = pd.to_datetime(
        raw["date"].astype(str) + " " + raw["time"].astype(str),
        format="%Y%m%d %H:%M",
        errors="coerce",
    )
    spread = raw["close"] * 0.0002
    return pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": pipeline_symbol,
            "open": pd.to_numeric(raw["open"], errors="coerce"),
            "high": pd.to_numeric(raw["high"], errors="coerce"),
            "low": pd.to_numeric(raw["low"], errors="coerce"),
            "close": pd.to_numeric(raw["close"], errors="coerce"),
            "volume": pd.to_numeric(raw["volume"], errors="coerce").fillna(0),
            "oi": pd.to_numeric(raw["oi"], errors="coerce"),
            "iv": pd.NA,
            "bid": raw["close"] - spread / 2,
            "ask": raw["close"] + spread / 2,
            "spot": raw["close"],
        }
    ).dropna(subset=["timestamp", "close"])


def load_dropbox_combined(
    root: str | Path | None = None,
    years: list[int] | None = None,
    output_dir: Path | None = None,
) -> Path:
    """
    Convert Dropbox BNF monthly files to pipeline CSV.

    Source: Trading Tuitions shared Dropbox zip
    https://www.dropbox.com/scl/fi/6u905yrr765taabwntf24/Intraday-1-Min-Data.zip
    """
    root = Path(root or DROPBOX_DIR)
    if not root.exists():
        raise FileNotFoundError(
            f"Dropbox data not found at {root}. "
            f"Download zip to {DATA_DIR / 'Intraday-1-Min-Data.zip'} and extract."
        )

    output_dir = output_dir or PUBLIC_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    patterns = ["*BNF.txt", "* BNF.txt"]
    files: list[Path] = []
    for pat in patterns:
        files.extend(root.rglob(pat))
    files = sorted({f for f in files if "NIFTY" not in f.name.upper() or "BANK" in f.name.upper()})
    files = [f for f in files if "BNF" in f.name.upper()]

    if years:
        files = [f for f in files if any(str(y) in str(f) for y in years)]

    if not files:
        raise RuntimeError(f"No BNF files found under {root}")

    parts = [_parse_file(f, TARGET_SYMBOL) for f in files]
    parts = [p for p in parts if not p.empty]
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    combined = combined.sort_values("timestamp")

    out = output_dir / "combined_fno_1min.csv"
    combined.to_csv(out, index=False)
    per_sym = output_dir / f"{TARGET_SYMBOL}.csv"
    combined.to_csv(per_sym, index=False)

    print(f"Dropbox BANKNIFTY: {len(combined):,} rows from {len(files)} monthly files")
    print(f"Date range: {combined['timestamp'].min()} -> {combined['timestamp'].max()}")
    print(f"Saved: {out}")
    return out
