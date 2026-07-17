"""FII/DII cash net flows — load/cache with lag-safe semantics documented in config."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DATA_DIR

FII_DII_CACHE = DATA_DIR / "macro" / "fii_dii_daily.csv"

# Public research JSON (NSE-sourced). Full history for bootstrap.
_HISTORY_URLS = (
    "https://fii-diidata.mrchartist.com/api/history-full",
    "https://raw.githubusercontent.com/MrChartist/fii-dii-data/main/data/history.json",
)
_HISTORY_CSV_URL = "https://fii-diidata.mrchartist.com/api/history-full.csv"


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Map various column names → date, fii_net, dii_net (₹ Cr)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "fii_net", "dii_net"])

    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]

    # Compact API keys: d, fn, dn
    rename = {}
    if "d" in work.columns and "date" not in work.columns:
        rename["d"] = "date"
    if "fn" in work.columns and "fii_net" not in work.columns:
        rename["fn"] = "fii_net"
    if "dn" in work.columns and "dii_net" not in work.columns:
        rename["dn"] = "dii_net"
    # Common verbose names
    for cand in ("fii_net", "fii net", "fii/fpi net", "fpi_net", "net_fii"):
        if cand in work.columns and "fii_net" not in work.columns and cand != "fii_net":
            rename[cand] = "fii_net"
    for cand in ("dii_net", "dii net", "net_dii"):
        if cand in work.columns and "dii_net" not in work.columns and cand != "dii_net":
            rename[cand] = "dii_net"
    if "date" not in work.columns:
        for cand in ("trade_date", "tradedate", "timestamp"):
            if cand in work.columns:
                rename[cand] = "date"
                break
    work = work.rename(columns=rename)

    if "fii_net" not in work.columns and {"fii_buy", "fii_sell"}.issubset(work.columns):
        work["fii_net"] = pd.to_numeric(work["fii_buy"], errors="coerce") - pd.to_numeric(
            work["fii_sell"], errors="coerce"
        )
    if "dii_net" not in work.columns and {"dii_buy", "dii_sell"}.issubset(work.columns):
        work["dii_net"] = pd.to_numeric(work["dii_buy"], errors="coerce") - pd.to_numeric(
            work["dii_sell"], errors="coerce"
        )
    # Compact buy/sell: fb/fs, db/ds
    if "fii_net" not in work.columns and {"fb", "fs"}.issubset(work.columns):
        work["fii_net"] = pd.to_numeric(work["fb"], errors="coerce") - pd.to_numeric(
            work["fs"], errors="coerce"
        )
    if "dii_net" not in work.columns and {"db", "ds"}.issubset(work.columns):
        work["dii_net"] = pd.to_numeric(work["db"], errors="coerce") - pd.to_numeric(
            work["ds"], errors="coerce"
        )

    need = {"date", "fii_net", "dii_net"}
    if not need.issubset(work.columns):
        return pd.DataFrame(columns=["date", "fii_net", "dii_net"])

    out = work[["date", "fii_net", "dii_net"]].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.tz_localize(None)
    out["fii_net"] = pd.to_numeric(out["fii_net"], errors="coerce")
    out["dii_net"] = pd.to_numeric(out["dii_net"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    return out.reset_index(drop=True)


def fetch_fii_dii(cache: Path | None = FII_DII_CACHE) -> pd.DataFrame:
    """
    Bootstrap / refresh FII DII daily net (₹ Cr).

    Prefer existing user cache; otherwise pull public history JSON/CSV.
    NSE same-day prints are provisional — callers must shift(1) before use.
    """
    cache = cache or FII_DII_CACHE
    cache.parent.mkdir(parents=True, exist_ok=True)

    existing = pd.DataFrame(columns=["date", "fii_net", "dii_net"])
    if cache.exists():
        try:
            existing = _normalize(pd.read_csv(cache, parse_dates=["date"]))
        except Exception:
            existing = pd.DataFrame(columns=["date", "fii_net", "dii_net"])

    fetched = pd.DataFrame(columns=["date", "fii_net", "dii_net"])
    errors: list[str] = []
    for url in _HISTORY_URLS:
        try:
            import urllib.request

            req = urllib.request.Request(
                url,
                headers={"User-Agent": "banknifty-daily-predictor/1.0 (research)"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = resp.read().decode("utf-8", errors="replace")
            import json

            obj = json.loads(payload)
            if isinstance(obj, dict):
                rows = obj.get("data") or obj.get("history") or obj.get("rows") or []
            else:
                rows = obj
            candidate = _normalize(pd.DataFrame(rows))
            if len(candidate) > len(fetched):
                fetched = candidate
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    if fetched.empty:
        try:
            fetched = _normalize(pd.read_csv(_HISTORY_CSV_URL))
        except Exception as exc_csv:
            errors.append(f"csv: {exc_csv}")
            print(f"  FII/DII fetch failed ({'; '.join(errors)})")
            if not existing.empty:
                print(f"  using existing cache {cache} rows={len(existing)}")
                return existing
            return pd.DataFrame(columns=["date", "fii_net", "dii_net"])

    if fetched.empty and existing.empty:
        print("  FII/DII unavailable (empty fetch and no cache)")
        return pd.DataFrame(columns=["date", "fii_net", "dii_net"])

    if existing.empty:
        out = fetched
    elif fetched.empty:
        out = existing
    else:
        out = (
            pd.concat([existing, fetched], ignore_index=True)
            .sort_values("date")
            .drop_duplicates("date", keep="last")
            .reset_index(drop=True)
        )

    out.to_csv(cache, index=False)
    print(f"  FII/DII cached {cache} rows={len(out)} {out['date'].min().date()} -> {out['date'].max().date()}")
    return out


def load_fii_dii(cache: Path | None = FII_DII_CACHE, refresh: bool = False) -> pd.DataFrame:
    cache = cache or FII_DII_CACHE
    if refresh or not cache.exists():
        return fetch_fii_dii(cache=cache)
    try:
        return _normalize(pd.read_csv(cache, parse_dates=["date"]))
    except Exception:
        return fetch_fii_dii(cache=cache)


def coverage_report(df: pd.DataFrame, panel_index: pd.DatetimeIndex) -> dict:
    """Report how much of the trading panel has non-null lagged FII available."""
    if df is None or df.empty:
        return {
            "rows": 0,
            "start": None,
            "end": None,
            "panel_days": int(len(panel_index)),
            "panel_overlap_frac": 0.0,
        }
    dates = set(pd.to_datetime(df["date"]).dt.normalize())
    panel_days = pd.DatetimeIndex(panel_index).normalize().unique()
    hit = sum(1 for d in panel_days if d in dates)
    return {
        "rows": int(len(df)),
        "start": str(pd.to_datetime(df["date"]).min().date()),
        "end": str(pd.to_datetime(df["date"]).max().date()),
        "panel_days": int(len(panel_days)),
        "panel_overlap_frac": float(hit / max(len(panel_days), 1)),
    }
