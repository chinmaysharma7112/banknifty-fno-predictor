"""Load and align daily FNO OHLC panel (BANKNIFTY + banks)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import PRIMARY_BANK_SYMBOLS_DAILY, TARGET_SYMBOL_DAILY


def load_daily_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    raw = pd.read_csv(path)
    if "timestamp" not in raw.columns or "symbol" not in raw.columns:
        raise ValueError("daily CSV needs timestamp + symbol columns")

    ts = pd.to_datetime(raw["timestamp"], errors="coerce", format="mixed")
    # Repair date-only / mixed formats that become NaT
    if ts.isna().any():
        ts2 = pd.to_datetime(
            raw["timestamp"].astype(str).str.slice(0, 10), errors="coerce"
        )
        ts = ts.fillna(ts2)
    raw["timestamp"] = ts
    raw = raw.dropna(subset=["timestamp", "close"])
    raw["date"] = raw["timestamp"].dt.normalize()
    raw = raw.sort_values(["symbol", "date"]).drop_duplicates(
        ["symbol", "date"], keep="last"
    )
    return raw.reset_index(drop=True)


def build_daily_panel(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per trading date; columns SYMBOL__field."""
    symbols = [TARGET_SYMBOL_DAILY] + [
        s for s in PRIMARY_BANK_SYMBOLS_DAILY if s in set(raw["symbol"])
    ]
    pieces = []
    for sym in symbols:
        sub = raw.loc[
            raw["symbol"] == sym, ["date", "open", "high", "low", "close", "volume"]
        ].copy()
        if sub.empty:
            continue
        sub = sub.set_index("date").sort_index()
        sub = sub.rename(columns={c: f"{sym}__{c}" for c in sub.columns})
        pieces.append(sub)
    if not pieces:
        raise ValueError("No symbols found for daily panel")
    panel = pd.concat(pieces, axis=1, join="outer").sort_index()
    tc = f"{TARGET_SYMBOL_DAILY}__close"
    panel = panel.dropna(subset=[tc])
    return panel
