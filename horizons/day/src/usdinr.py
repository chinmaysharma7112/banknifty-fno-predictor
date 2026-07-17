"""USDINR spot daily fetch + cache (Yahoo Finance)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DATA_DIR

USDINR_CACHE = DATA_DIR / "yahoo" / "usdinr_daily.csv"


def fetch_usdinr(days: int = 8000, cache: Path | None = USDINR_CACHE) -> pd.DataFrame:
    """Download USDINR spot daily close; cache to disk."""
    cache = cache or USDINR_CACHE
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yfinance as yf

        # Max history: start early enough for 26y panel overlap
        raw = yf.download(
            "USDINR=X",
            start="2000-01-01",
            interval="1d",
            progress=False,
            auto_adjust=False,
        )
        if raw is None or raw.empty:
            # Fallback shorter window
            raw = yf.download(
                "USDINR=X",
                period=f"{max(days, 30)}d",
                interval="1d",
                progress=False,
                auto_adjust=False,
            )
        if raw is None or raw.empty:
            raise RuntimeError("empty USDINR download")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        out = raw.reset_index()
        date_col = "Date" if "Date" in out.columns else out.columns[0]
        out = out.rename(columns={date_col: "date", "Close": "usdinr"})
        out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
        out = out[["date", "usdinr"]].dropna()
        out = out.sort_values("date").drop_duplicates("date", keep="last")
        out.to_csv(cache, index=False)
        return out
    except Exception as exc:
        if cache.exists():
            print(f"  USDINR download failed ({exc}); using cache {cache}")
            return pd.read_csv(cache, parse_dates=["date"])
        print(f"  USDINR unavailable: {exc}")
        return pd.DataFrame(columns=["date", "usdinr"])


def load_usdinr(cache: Path | None = USDINR_CACHE, refresh: bool = False) -> pd.DataFrame:
    cache = cache or USDINR_CACHE
    if refresh or not cache.exists():
        return fetch_usdinr(cache=cache)
    return pd.read_csv(cache, parse_dates=["date"])
