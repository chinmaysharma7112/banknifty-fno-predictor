"""Load and align multi-symbol 1-minute FNO CSV data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import ALL_SYMBOLS, BANK_AUX_CUTOFF, EXTRA_BANK_SYMBOLS, MARKET_CLOSE, MARKET_OPEN, TARGET_SYMBOL

REQUIRED_COLUMNS = [
    "timestamp",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
]

OPTIONAL_COLUMNS = ["oi", "iv", "bid", "ask", "spot"]


def load_fno_csv(path: str | Path) -> pd.DataFrame:
    """Load a single CSV or a directory of per-symbol CSV files."""
    path = Path(path)
    if path.is_dir():
        frames = []
        for csv_file in sorted(path.glob("*.csv")):
            frames.append(pd.read_csv(csv_file))
        if not frames:
            raise FileNotFoundError(f"No CSV files found in {path}")
        raw = pd.concat(frames, ignore_index=True)
    else:
        raw = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in OPTIONAL_COLUMNS:
        if col not in raw.columns:
            raw[col] = pd.NA

    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    return raw


def filter_session(df: pd.DataFrame) -> pd.DataFrame:
    """Keep regular NSE F&O session bars only."""
    ts = df["timestamp"]
    minutes = ts.dt.hour * 60 + ts.dt.minute
    open_min = _to_minutes(MARKET_OPEN)
    close_min = _to_minutes(MARKET_CLOSE)
    mask = (minutes >= open_min) & (minutes <= close_min)
    return df.loc[mask].copy()


def build_aligned_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot symbols into wide 1-minute panel indexed by timestamp.
    Returns one row per minute with prefixed columns per symbol.
    """
    raw = filter_session(raw)
    symbols_present = set(raw["symbol"].unique())
    missing = set(ALL_SYMBOLS) - symbols_present
    if TARGET_SYMBOL in missing:
        raise ValueError(f"Target symbol {TARGET_SYMBOL} is required")

    pieces = []
    for symbol in ALL_SYMBOLS:
        if symbol not in symbols_present:
            continue
        sub = raw.loc[raw["symbol"] == symbol].copy()
        sub = sub.drop_duplicates("timestamp", keep="last")
        sub = sub.set_index("timestamp")
        sub = sub.drop(columns=["symbol"], errors="ignore")
        rename = {
            col: f"{symbol}__{col}"
            for col in sub.columns
            if col != "symbol"
        }
        sub = sub.rename(columns=rename)
        pieces.append(sub)

    panel = pd.concat(pieces, axis=1).sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]
    return mask_aux_banks_after_cutoff(panel)


def mask_aux_banks_after_cutoff(panel: pd.DataFrame) -> pd.DataFrame:
    """Blank extra bank columns after BANK_AUX_CUTOFF (no 2023+ Yahoo filler)."""
    cutoff = pd.Timestamp(BANK_AUX_CUTOFF)
    if panel.empty:
        return panel
    panel = panel.copy()
    after = panel.index > cutoff
    if not after.any():
        return panel
    for bank in EXTRA_BANK_SYMBOLS:
        cols = [c for c in panel.columns if c.startswith(f"{bank}__")]
        if cols:
            panel.loc[after, cols] = pd.NA
    return panel


def _to_minutes(hhmm: str) -> int:
    hour, minute = map(int, hhmm.split(":"))
    return hour * 60 + minute
