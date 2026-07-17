"""India VIX fetch + asof-merge onto 1-min panels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR

VIX_CACHE = DATA_DIR / "yahoo" / "india_vix_daily.csv"


def fetch_india_vix(days: int = 400, cache: Path | None = VIX_CACHE) -> pd.DataFrame:
    """Download India VIX daily close; cache to disk."""
    cache = cache or VIX_CACHE
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yfinance as yf

        raw = yf.download(
            "^INDIAVIX",
            period=f"{max(days, 30)}d",
            interval="1d",
            progress=False,
            auto_adjust=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError("empty VIX download")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0] for c in raw.columns]
        out = raw.reset_index()
        date_col = "Date" if "Date" in out.columns else out.columns[0]
        out = out.rename(columns={date_col: "date", "Close": "india_vix"})
        out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
        out = out[["date", "india_vix"]].dropna()
        out.to_csv(cache, index=False)
        return out
    except Exception as exc:
        if cache.exists():
            print(f"  India VIX download failed ({exc}); using cache {cache}")
            return pd.read_csv(cache, parse_dates=["date"])
        print(f"  India VIX unavailable: {exc}")
        return pd.DataFrame(columns=["date", "india_vix"])


def load_india_vix(cache: Path | None = VIX_CACHE, refresh: bool = False) -> pd.DataFrame:
    cache = cache or VIX_CACHE
    if refresh or not cache.exists():
        return fetch_india_vix(cache=cache)
    return pd.read_csv(cache, parse_dates=["date"])


def merge_vix_onto_panel(df: pd.DataFrame, vix: pd.DataFrame | None = None) -> pd.DataFrame:
    """Forward-fill daily India VIX onto minute index."""
    if vix is None:
        vix = load_india_vix()
    if vix is None or vix.empty:
        df["india_vix"] = np.nan
        df["india_vix_chg"] = np.nan
        df["india_vix_z"] = np.nan
        return df

    v = vix.copy()
    v["date"] = pd.to_datetime(v["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    v = v.sort_values("date").drop_duplicates("date", keep="last")
    # Use prior session's close only — same-day VIX is not known intraday
    v["india_vix"] = v["india_vix"].shift(1)
    v = v.dropna(subset=["india_vix"])
    left = pd.DataFrame(
        {
            "ts": df.index,
            "date": pd.to_datetime(df.index).tz_localize(None).normalize().astype("datetime64[ns]"),
        }
    )
    merged = pd.merge_asof(
        left.sort_values("date"),
        v.rename(columns={"date": "vdate"}),
        left_on="date",
        right_on="vdate",
        direction="backward",
    )
    merged = merged.set_index("ts").reindex(df.index)
    vix = pd.to_numeric(merged["india_vix"], errors="coerce")
    med = vix.rolling(20, min_periods=5).median()
    mad = (vix - med).abs().rolling(20, min_periods=5).median()
    extra = pd.DataFrame(
        {
            "india_vix": vix,
            "india_vix_chg": vix.diff(),
            "india_vix_z": (vix - med) / mad.replace(0, np.nan),
        },
        index=df.index,
    )
    overlap = [c for c in extra.columns if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    return pd.concat([base, extra], axis=1)
