"""Download public market data (Yahoo Finance + NSE) — no broker login."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import LIVE_SYMBOLS, MONITOR, PUBLIC_DIR, TARGET_SYMBOL

# Yahoo Finance tickers mapped to pipeline symbols.
YAHOO_TICKERS: dict[str, str] = {
    TARGET_SYMBOL: "^NSEBANK",
    "HDFCBANK_FUT": "HDFCBANK.NS",
    "ICICIBANK_FUT": "ICICIBANK.NS",
    "SBIN_FUT": "SBIN.NS",
    "KOTAKBANK_FUT": "KOTAKBANK.NS",
    "AXISBANK_FUT": "AXISBANK.NS",
    "PNB_FUT": "PNB.NS",
    "CANBK_FUT": "CANBK.NS",
    "FEDERALBNK_FUT": "FEDERALBNK.NS",
    "YESBANK_FUT": "YESBANK.NS",
    "AUBANK_FUT": "AUBANK.NS",
    "INDUSINDBK_FUT": "INDUSINDBK.NS",
    "IDFCFIRSTB_FUT": "IDFCFIRSTB.NS",
    "BANDHANBNK_FUT": "BANDHANBNK.NS",
    "MAHABANK_FUT": "MAHABANK.NS",
}

# Yahoo intraday limits (approximate)
INTERVAL_MAX_DAYS = {
    "1m": 7,
    "2m": 7,
    "5m": 60,
    "15m": 60,
    "1h": 730,
    "1d": 3650,
}


def _pick_interval(days: int, preferred: str = "1m") -> str:
    """Pick finest interval Yahoo allows for the requested history."""
    order = ["1m", "5m", "15m", "1h", "1d"]
    if preferred in order:
        start = order.index(preferred)
        order = order[start:] + order[:start]
    for interval in order:
        if days <= INTERVAL_MAX_DAYS.get(interval, days):
            return interval
    return "1d"


def _flatten_yahoo(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance multi-index columns to single OHLCV frame."""
    if df.empty:
        return df
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]).lower() for c in out.columns]
    else:
        out.columns = [str(c).lower() for c in out.columns]
    return out


def _to_pipeline_rows(symbol: str, df: pd.DataFrame, spot: float | None = None) -> pd.DataFrame:
    """Convert OHLCV history into unified pipeline CSV schema."""
    if df.empty:
        return pd.DataFrame()

    work = _flatten_yahoo(df)
    work = work.reset_index()
    ts_col = work.columns[0]
    work = work.rename(
        columns={
            ts_col: "timestamp",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        }
    )
    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.tz_localize(None)

    # Keep NSE cash session roughly 09:15-15:30 IST
    minutes = work["timestamp"].dt.hour * 60 + work["timestamp"].dt.minute
    work = work.loc[(minutes >= 9 * 60 + 15) & (minutes <= 15 * 60 + 30)].copy()

    if work.empty:
        return work

    # Resample 5m/15m/etc to 1m-like bars via forward-fill for pipeline compatibility
    # (labels still use 2-bar shift = 2 minutes only when source is 1m)
    spread = work["close"] * 0.0002
    work["bid"] = work["close"] - spread / 2
    work["ask"] = work["close"] + spread / 2
    work["oi"] = pd.NA
    work["iv"] = pd.NA
    work["spot"] = spot if spot is not None else work["close"]
    work["symbol"] = symbol
    work["volume"] = work["volume"].fillna(0)

    return work[
        [
            "timestamp",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "oi",
            "iv",
            "bid",
            "ask",
            "spot",
        ]
    ]


def fetch_symbol(
    pipeline_symbol: str,
    days: int = 7,
    interval: str | None = None,
) -> pd.DataFrame:
    """Fetch one symbol from Yahoo Finance."""
    ticker = YAHOO_TICKERS.get(pipeline_symbol)
    if not ticker:
        raise ValueError(f"No public ticker mapped for {pipeline_symbol}")

    use_interval = interval or _pick_interval(days, preferred="1m")
    max_days = INTERVAL_MAX_DAYS.get(use_interval, days)
    use_days = min(days, max_days)

    end = datetime.now()
    start = end - timedelta(days=use_days)

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval=use_interval,
        progress=False,
        auto_adjust=True,
    )
    spot = None
    if pipeline_symbol == TARGET_SYMBOL:
        spot = None  # index; spot equals close in output rows

    rows = _to_pipeline_rows(pipeline_symbol, raw, spot=spot)
    if not rows.empty and use_interval != "1m":
        rows = _upsample_to_1m(rows)

    return rows


def _upsample_to_1m(rows: pd.DataFrame) -> pd.DataFrame:
    """Upsample coarser bars to 1-minute grid for the existing pipeline."""
    rows = rows.set_index("timestamp").sort_index()
    symbol = rows["symbol"].iloc[0]
    numeric = rows[["open", "high", "low", "close", "volume", "bid", "ask", "spot"]]
    numeric = numeric.resample("1min").ffill()
    out = numeric.reset_index()
    out["symbol"] = symbol
    out["oi"] = pd.NA
    out["iv"] = pd.NA
    return out[
        [
            "timestamp",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "oi",
            "iv",
            "bid",
            "ask",
            "spot",
        ]
    ]


def fetch_all_public(
    days: int = 7,
    interval: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """
    Fetch Bank Nifty + major bank data from public Yahoo Finance feed.

    Notes:
    - No Zerodha/Groww login required.
    - Free 1-minute history is limited to ~7 days on Yahoo.
    - Cash/index prices are used as FNO proxies on free feeds.
    """
    output_dir = output_dir or PUBLIC_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    chosen_interval = interval or _pick_interval(days, preferred="1m")
    effective_days = min(days, INTERVAL_MAX_DAYS.get(chosen_interval, days))

    print(f"Fetching public data via Yahoo Finance")
    print(f"  Interval : {chosen_interval} (max {INTERVAL_MAX_DAYS.get(chosen_interval)} days)")
    print(f"  Days     : {effective_days}")
    print(f"  Symbols  : {len(YAHOO_TICKERS)}")
    if effective_days < days:
        print(
            f"  Note     : Requested {days} days but free feed allows "
            f"{effective_days} days at {chosen_interval}."
        )
    print()

    frames: list[pd.DataFrame] = []
    for pipeline_symbol, yahoo_ticker in YAHOO_TICKERS.items():
        print(f"  Downloading {pipeline_symbol} ({yahoo_ticker})...")
        try:
            part = fetch_symbol(
                pipeline_symbol,
                days=effective_days,
                interval=chosen_interval,
            )
            if part.empty:
                print(f"    Warning: no rows for {pipeline_symbol}")
                continue
            per_file = output_dir / f"{pipeline_symbol}.csv"
            part.to_csv(per_file, index=False)
            frames.append(part)
            print(f"    Saved {len(part):,} rows -> {per_file.name}")
        except Exception as exc:
            print(f"    Error: {pipeline_symbol}: {exc}")
        time.sleep(0.4)

    if not frames:
        raise RuntimeError(
            "No public data downloaded. Check internet connection and try again."
        )

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    combined_path = output_dir / "combined_fno_1min.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nCombined file: {combined_path} ({len(combined):,} rows)")
    return combined_path


_live_cache: tuple[float, pd.DataFrame] | None = None


def fetch_live_primary(
    days: int = 7,
    interval: str | None = None,
    cache_ttl: int | None = None,
) -> pd.DataFrame:
    """
    Fetch fresh 1-minute bars for live prediction (no broker login).

    Uses Bank Nifty index + 8 primary bank cash proxies from Yahoo Finance.
    Parallel download + short TTL cache for 30-second monitor polls.
    """
    global _live_cache
    ttl = MONITOR["data_cache_seconds"] if cache_ttl is None else cache_ttl
    now = time.time()
    if _live_cache is not None and (now - _live_cache[0]) < ttl:
        return _live_cache[1].copy()

    chosen_interval = interval or _pick_interval(days, preferred="1m")
    effective_days = min(days, INTERVAL_MAX_DAYS.get(chosen_interval, days))

    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=min(9, len(LIVE_SYMBOLS))) as pool:
        futures = {
            pool.submit(fetch_symbol, sym, effective_days, chosen_interval): sym
            for sym in LIVE_SYMBOLS
            if YAHOO_TICKERS.get(sym)
        }
        for future in as_completed(futures):
            try:
                part = future.result()
                if not part.empty:
                    frames.append(part)
            except Exception:
                continue

    if not frames:
        raise RuntimeError(
            "No live data from Yahoo Finance. Check internet and market hours."
        )

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    _live_cache = (now, combined)
    return combined.copy()


def try_fetch_nse_openchart(
    days: int = 7,
    output_dir: Path | None = None,
) -> Path | None:
    """
    Optional NSE charting fetch via openchart (when NSE API responds).
    Returns None if NSE returns empty data.
    """
    try:
        from datetime import datetime as dt, timedelta
        from openchart import NSEData
    except ImportError:
        return None

    output_dir = output_dir or PUBLIC_DIR
    nse = NSEData()
    end = dt.now()
    start = end - timedelta(days=days)

    fo = nse.search("BANKNIFTY", "FO")
    if fo is None or fo.empty:
        return None
    futs = fo.loc[fo["type"].astype(str).str.contains("Fut", case=False, na=False)]
    if futs.empty:
        return None

    symbol = str(futs.iloc[0]["symbol"])
    raw = nse.historical(symbol, "FO", start, end, "1m")
    if raw is None or raw.empty:
        return None

    raw = raw.reset_index()
    raw.columns = [str(c).lower() for c in raw.columns]
    ts_col = raw.columns[0]
    rows = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw[ts_col]).dt.tz_localize(None),
            "symbol": TARGET_SYMBOL,
            "open": raw["open"],
            "high": raw["high"],
            "low": raw["low"],
            "close": raw["close"],
            "volume": raw.get("volume", 0),
            "oi": pd.NA,
            "iv": pd.NA,
            "bid": raw["close"] * 0.9999,
            "ask": raw["close"] * 1.0001,
            "spot": raw["close"],
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "combined_fno_1min.csv"
    rows.to_csv(path, index=False)
    return path
