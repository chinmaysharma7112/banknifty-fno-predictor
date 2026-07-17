"""Zerodha Kite Connect — live & historical BNF future data."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from config import DATA_DIR, KITE_TRAIN, LIVE_SYMBOLS, PRIMARY_BANK_SYMBOLS, TARGET_SYMBOL

KITE_DIR = DATA_DIR / "kite"
DEFAULT_KITE_HISTORY = KITE_DIR / "history_3y_1min.csv"

_NFO_INSTRUMENTS_CACHE: list[dict] | None = None
_NFO_INSTRUMENTS_TS: float = 0.0
_NFO_INSTRUMENTS_TTL = 3600.0


def get_nfo_instruments(kite, force: bool = False) -> list[dict]:
    """Cached NFO instrument master with retry (shared by FUT + options)."""
    global _NFO_INSTRUMENTS_CACHE, _NFO_INSTRUMENTS_TS
    now = time.time()
    if (
        not force
        and _NFO_INSTRUMENTS_CACHE is not None
        and (now - _NFO_INSTRUMENTS_TS) < _NFO_INSTRUMENTS_TTL
    ):
        return _NFO_INSTRUMENTS_CACHE

    last_err: Exception | None = None
    for attempt in range(6):
        try:
            rows = list(kite.instruments("NFO"))
            _NFO_INSTRUMENTS_CACHE = rows
            _NFO_INSTRUMENTS_TS = time.time()
            return rows
        except Exception as exc:
            last_err = exc
            wait = 5 + attempt * 8
            print(f"  instruments NFO retry {attempt + 1}/6 in {wait}s ({exc})")
            time.sleep(wait)
    raise RuntimeError(f"Failed to load NFO instruments: {last_err}")


# NSE equity symbols for Nifty Bank + extras (Kite tokens resolved at runtime)
BANK_KITE_SYMBOLS: dict[str, str] = {
    # Current Nifty Bank (14)
    "HDFCBANK_FUT": "HDFCBANK",
    "ICICIBANK_FUT": "ICICIBANK",
    "SBIN_FUT": "SBIN",
    "KOTAKBANK_FUT": "KOTAKBANK",
    "AXISBANK_FUT": "AXISBANK",
    "BANKBARODA_FUT": "BANKBARODA",
    "PNB_FUT": "PNB",
    "CANBK_FUT": "CANBK",
    "UNIONBANK_FUT": "UNIONBANK",
    "FEDERALBNK_FUT": "FEDERALBNK",
    "INDUSINDBK_FUT": "INDUSINDBK",
    "AUBANK_FUT": "AUBANK",
    "IDFCFIRSTB_FUT": "IDFCFIRSTB",
    "YESBANK_FUT": "YESBANK",
    # Extra sector banks (optional)
    "BANDHANBNK_FUT": "BANDHANBNK",
    "MAHABANK_FUT": "MAHABANK",
    "RBLBANK_FUT": "RBLBANK",
    "BANKINDIA_FUT": "BANKINDIA",
    "INDIANB_FUT": "INDIANB",
}


def _load_env() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip())


def get_kite():
    """Return authenticated KiteConnect session."""
    _load_env()
    from kiteconnect import KiteConnect

    api_key = os.environ.get("KITE_API_KEY", "")
    access_token = os.environ.get("KITE_ACCESS_TOKEN", "")
    if not api_key or not access_token:
        raise RuntimeError(
            "Missing KITE_API_KEY or KITE_ACCESS_TOKEN in .env\n"
            "Run: python scripts/kite_login.py"
        )
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    return kite


def find_banknifty_fut_token(kite) -> tuple[str, int]:
    """Return (tradingsymbol, instrument_token) for nearest Bank Nifty future."""
    instruments = get_nfo_instruments(kite)
    futs = [
        i
        for i in instruments
        if i.get("name") == "BANKNIFTY"
        and i.get("instrument_type") == "FUT"
        and i.get("segment") == "NFO-FUT"
    ]
    if not futs:
        raise RuntimeError("No BANKNIFTY FUT found in NFO instruments")
    futs.sort(key=lambda x: x["expiry"])
    row = futs[0]
    return row["tradingsymbol"], int(row["instrument_token"])


def find_banknifty_index_token(kite) -> int | None:
    """NSE NIFTY BANK index token (minute data from ~2015)."""
    for inst in kite.instruments("NSE"):
        name = str(inst.get("name", "")).upper()
        sym = str(inst.get("tradingsymbol", "")).upper()
        if name == "NIFTY BANK" or sym == "NIFTY BANK":
            return int(inst["instrument_token"])
    return None


def _candles_to_rows(symbol: str, candles: list) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(candles)
    df = df.rename(
        columns={
            "date": "timestamp",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        }
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df["symbol"] = symbol
    if "oi" in df.columns:
        df["oi"] = df["oi"]
    else:
        df["oi"] = pd.NA
    df["iv"] = pd.NA
    spread = df["close"] * 0.0001
    df["bid"] = df["close"] - spread / 2
    df["ask"] = df["close"] + spread / 2
    df["spot"] = df["close"]
    return df[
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


def kite_configured() -> bool:
    """True if .env has API key + today's access token."""
    _load_env()
    return bool(
        os.environ.get("KITE_API_KEY")
        and os.environ.get("KITE_ACCESS_TOKEN")
    )


_kite_cache: tuple[float, pd.DataFrame, str] | None = None


def fetch_kite_live(
    days: int = 5,
    cache_ttl: int | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Fetch 1-minute candles from Kite for BANKNIFTY FUT + 8 bank equities.
    Returns (dataframe, tradingsymbol e.g. BANKNIFTY25JULFUT).
    Requires paid Kite Connect (₹500/mo) + valid access token.
    """
    global _kite_cache
    from config import MONITOR

    ttl = MONITOR["data_cache_seconds"] if cache_ttl is None else cache_ttl
    now_ts = datetime.now().timestamp()
    if ttl > 0 and _kite_cache is not None and (now_ts - _kite_cache[0]) < ttl:
        return _kite_cache[1].copy(), _kite_cache[2]

    kite = get_kite()
    end = datetime.now()
    start = end - timedelta(days=days)
    frames: list[pd.DataFrame] = []

    bnf_sym, bnf_token = find_banknifty_fut_token(kite)
    candles = kite.historical_data(bnf_token, start, end, interval="minute")
    part = _candles_to_rows(TARGET_SYMBOL, candles)
    if not part.empty:
        frames.append(part)

    nse_instruments = {
        i["tradingsymbol"]: i["instrument_token"] for i in kite.instruments("NSE")
    }
    for pipeline_sym, nse_sym in BANK_KITE_SYMBOLS.items():
        token = nse_instruments.get(nse_sym)
        if not token:
            continue
        try:
            candles = kite.historical_data(token, start, end, interval="minute")
            part = _candles_to_rows(pipeline_sym, candles)
            if not part.empty:
                frames.append(part)
        except Exception:
            continue

    if not frames:
        raise RuntimeError("No Kite candle data returned")

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])

    if KITE_TRAIN.get("fetch_options", True):
        combined = _append_atm_options(kite, combined, end - timedelta(days=min(days, 60)), end)

    KITE_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(KITE_DIR / "live_1min.csv", index=False)
    _kite_cache = (now_ts, combined, bnf_sym)
    return combined.copy(), bnf_sym


def fetch_kite_historical(days: int = 60) -> tuple[pd.DataFrame, str]:
    """
    Fetch up to 60 days of 1m history for training (no cache).
    Kite Connect minute candle limit is ~60 calendar days.
    """
    global _live_cache
    _live_cache = None  # force fresh pull

    kite = get_kite()
    end = datetime.now()
    start = end - timedelta(days=min(days, 60))
    frames: list[pd.DataFrame] = []

    bnf_sym, bnf_token = find_banknifty_fut_token(kite)
    candles = kite.historical_data(bnf_token, start, end, interval="minute")
    part = _candles_to_rows(TARGET_SYMBOL, candles)
    if not part.empty:
        frames.append(part)

    nse_instruments = {
        i["tradingsymbol"]: i["instrument_token"] for i in kite.instruments("NSE")
    }
    for pipeline_sym, nse_sym in BANK_KITE_SYMBOLS.items():
        token = nse_instruments.get(nse_sym)
        if not token:
            continue
        try:
            candles = kite.historical_data(token, start, end, interval="minute")
            part = _candles_to_rows(pipeline_sym, candles)
            if not part.empty:
                frames.append(part)
        except Exception:
            continue

    if not frames:
        raise RuntimeError("No Kite historical data returned")

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])

    if KITE_TRAIN.get("fetch_options", True):
        combined = _append_atm_options(kite, combined, start, end)

    KITE_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(KITE_DIR / "train_1min.csv", index=False)
    return combined, bnf_sym


def _append_atm_options(
    kite,
    combined: pd.DataFrame,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    """Merge ATM CE/PE 1m bars into panel when Kite options are enabled."""
    try:
        from src.kite_options import fetch_atm_option_bars

        opt_df, contracts = fetch_atm_option_bars(kite, start, end)
        if opt_df.empty:
            return combined
        if contracts:
            print(
                f"  ATM options: {contracts.ce_symbol} / {contracts.pe_symbol} "
                f"({len(opt_df):,} rows)"
            )
        merged = pd.concat([combined, opt_df], ignore_index=True)
        return merged.sort_values(["timestamp", "symbol"])
    except Exception as exc:
        print(f"  ATM options skipped: {exc}")
        return combined


def _fetch_minute_chunks(
    kite,
    token: int,
    pipeline_symbol: str,
    start: datetime,
    end: datetime,
    continuous: bool = False,
    pause_sec: float = 0.45,
) -> pd.DataFrame:
    """Pull 1m candles in 59-day batches (Kite max 60 days per call)."""
    chunk_days = 59
    parts: list[pd.DataFrame] = []
    cur = start
    while cur < end:
        chunk_end = min(cur + timedelta(days=chunk_days), end)
        try:
            candles = kite.historical_data(
                token,
                cur,
                chunk_end,
                interval="minute",
                continuous=continuous,
            )
            part = _candles_to_rows(pipeline_symbol, candles)
            if not part.empty:
                parts.append(part)
                print(
                    f"    {pipeline_symbol} {cur.date()} -> {chunk_end.date()}: "
                    f"{len(part):,} rows"
                )
        except Exception as exc:
            print(f"    {pipeline_symbol} chunk failed {cur.date()}: {exc}")
        time.sleep(pause_sec)
        cur = chunk_end + timedelta(minutes=1)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    return out.sort_values("timestamp")


def fetch_kite_years(
    years: int = 3,
    use_fut_continuous: bool = True,
    pause_sec: float = 0.45,
) -> Path:
    """
    Download multi-year 1m history from Kite (59-day chunks).

    - BANKNIFTY_FUT: continuous future series (or index fallback)
    - 8 banks: NSE cash equity 1m (~2015+)
    Kite limit: 60 days per request; ~3 years of 1m available for most symbols.
    """
    kite = get_kite()
    end = datetime.now()
    start = end - timedelta(days=365 * years)

    KITE_DIR.mkdir(parents=True, exist_ok=True)
    all_frames: list[pd.DataFrame] = []

    print(f"Kite 1m history download: {start.date()} -> {end.date()} ({years}y)")
    print()

    # Bank Nifty: minute + continuous not supported — use NIFTY BANK index for years
    bnf_sym, _ = find_banknifty_fut_token(kite)
    print(f"BNF live contract: {bnf_sym}")
    idx_token = find_banknifty_index_token(kite)
    if idx_token:
        print("  Downloading BANKNIFTY_FUT via NIFTY BANK index (1m from ~2015)...")
        bnf = _fetch_minute_chunks(
            kite, idx_token, TARGET_SYMBOL, start, end, False, pause_sec
        )
    else:
        print("  Index not found — using current FUT contract only...")
        _, bnf_token = find_banknifty_fut_token(kite)
        bnf = _fetch_minute_chunks(
            kite, bnf_token, TARGET_SYMBOL, start, end, False, pause_sec
        )
    if not bnf.empty:
        all_frames.append(bnf)

    nse_map = {
        i["tradingsymbol"]: int(i["instrument_token"])
        for i in kite.instruments("NSE")
    }
    for pipeline_sym, nse_sym in BANK_KITE_SYMBOLS.items():
        token = nse_map.get(nse_sym)
        if not token:
            print(f"  Skip {pipeline_sym}: not on NSE")
            continue
        print(f"  {pipeline_sym} ({nse_sym})...")
        part = _fetch_minute_chunks(
            kite, token, pipeline_sym, start, end, False, pause_sec
        )
        if not part.empty:
            all_frames.append(part)

    if not all_frames:
        raise RuntimeError("No Kite history downloaded")

    combined = pd.concat(all_frames, ignore_index=True).sort_values(
        ["timestamp", "symbol"]
    )
    out_path = KITE_DIR / f"history_{years}y_1min.csv"
    combined.to_csv(out_path, index=False)
    print(f"\nSaved {len(combined):,} rows -> {out_path}")
    return out_path
