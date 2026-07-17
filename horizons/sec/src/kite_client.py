"""Zerodha Kite Connect helpers for second-horizon stream."""

from __future__ import annotations

import os
import pickle
import time
from datetime import date, datetime
from pathlib import Path

from config import BANK_NSE_SYMBOLS, OUTPUT_DIR, STRIKE_STEP, TARGET_FUT

_INSTR_CACHE_DIR = OUTPUT_DIR / "cache"
_INSTR_CACHE_TTL_SEC = 6 * 3600  # reuse within session / day to avoid Kite 429s


def _as_date(value) -> date:
    """Kite expiry may be datetime.date or datetime.datetime."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _load_env() -> None:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / ".env",  # horizons/sec/.env
        here.parents[3] / ".env",  # unified project root .env
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip())


def kite_configured() -> bool:
    _load_env()
    return bool(os.environ.get("KITE_API_KEY") and os.environ.get("KITE_ACCESS_TOKEN"))


def get_kite():
    _load_env()
    from kiteconnect import KiteConnect

    api_key = os.environ.get("KITE_API_KEY", "")
    access_token = os.environ.get("KITE_ACCESS_TOKEN", "")
    if not api_key or not access_token:
        raise RuntimeError("Missing KITE_API_KEY or KITE_ACCESS_TOKEN in .env")
    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    return kite


def _instruments(kite, exchange: str) -> list[dict]:
    """Fetch instruments with on-disk cache (avoids Too many requests on restarts)."""
    _INSTR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    day = datetime.now().strftime("%Y-%m-%d")
    path = _INSTR_CACHE_DIR / f"instruments_{exchange}_{day}.pkl"
    if path.exists():
        age = time.time() - path.stat().st_mtime
        if age < _INSTR_CACHE_TTL_SEC:
            try:
                return pickle.loads(path.read_bytes())
            except Exception:
                pass
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            data = kite.instruments(exchange)
            try:
                path.write_bytes(pickle.dumps(data))
            except Exception:
                pass
            return data
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if "too many" in msg or "rate" in msg:
                wait = 30 * (attempt + 1)
                print(f"Kite instruments {exchange} rate-limited; retry in {wait}s ({attempt + 1}/6)")
                time.sleep(wait)
                continue
            raise
    raise last_err  # type: ignore[misc]


def find_banknifty_fut_token(kite) -> tuple[str, int]:
    instruments = _instruments(kite, "NFO")
    futs = [
        i
        for i in instruments
        if i.get("name") == TARGET_FUT
        and i.get("instrument_type") == "FUT"
        and i.get("segment") == "NFO-FUT"
    ]
    if not futs:
        raise RuntimeError("No BANKNIFTY futures found")
    futs.sort(key=lambda x: _as_date(x["expiry"]))
    today = datetime.now().date()
    nearest = next((f for f in futs if _as_date(f["expiry"]) >= today), futs[0])
    return nearest["tradingsymbol"], int(nearest["instrument_token"])


def resolve_bank_tokens(kite) -> dict[str, int]:
    nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in _instruments(kite, "NSE")}
    out: dict[str, int] = {}
    for sym in BANK_NSE_SYMBOLS:
        tok = nse.get(sym)
        if tok:
            out[sym] = tok
    return out


def resolve_nifty50_token(kite) -> int | None:
    """NSE index token for NIFTY 50 (optional market context)."""
    from config import NIFTY50_NSE, SUBSCRIBE_NIFTY50

    if not SUBSCRIBE_NIFTY50:
        return None
    nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in _instruments(kite, "NSE")}
    return nse.get(NIFTY50_NSE)


def _nearest_weekly_expiry(instruments: list[dict], asof: datetime | None = None):
    asof = asof or datetime.now()
    opts = [
        i
        for i in instruments
        if i.get("name") == TARGET_FUT and i.get("instrument_type") in ("CE", "PE")
    ]
    expiries = sorted({_as_date(i["expiry"]) for i in opts})
    today = asof.date()
    for e in expiries:
        if e >= today:
            return e
    return expiries[-1] if expiries else None


def resolve_atm_option_tokens(
    kite,
    spot: float,
    offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
) -> dict[str, dict]:
    """
    Return map symbol -> {token, strike, type, bid, ask, oi, ltp} keys filled later.
    Keys like CE_0, PE_0, CE_-1, ...
    """
    instruments = _instruments(kite, "NFO")
    expiry = _nearest_weekly_expiry(instruments)
    if expiry is None:
        return {}

    atm = int(round(spot / STRIKE_STEP) * STRIKE_STEP)
    by_key: dict[str, dict] = {}
    for off in offsets:
        strike = atm + off * STRIKE_STEP
        for itype in ("CE", "PE"):
            match = next(
                (
                    i
                    for i in instruments
                    if i.get("name") == TARGET_FUT
                    and i.get("instrument_type") == itype
                    and int(i.get("strike", 0)) == strike
                    and _as_date(i["expiry"]) == expiry
                ),
                None,
            )
            if match:
                key = f"{itype}_{off:+d}".replace("+", "") if off != 0 else f"{itype}_0"
                # normalize key: CE_0, CE_-1, CE_1, ...
                key = f"{itype}_{off}"
                by_key[key] = {
                    "tradingsymbol": match["tradingsymbol"],
                    "token": int(match["instrument_token"]),
                    "strike": strike,
                    "type": itype,
                    "offset": off,
                    "expiry": str(expiry),
                    "lot_size": int(match.get("lot_size") or 15),
                }
    return by_key


def fetch_vix_ltp(kite) -> float | None:
    """Best-effort India VIX quote (not a true 1s series)."""
    try:
        q = kite.ltp(["NSE:INDIA VIX"])
        return float(q["NSE:INDIA VIX"]["last_price"])
    except Exception:
        return None
