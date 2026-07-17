"""Bank Nifty option chain — quotes, ATM resolution, historical/live 1m fetch."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from config import KITE_TRAIN, OPTION_SYMBOLS, TRADING
from src.kite_client import find_banknifty_fut_token, get_kite, get_nfo_instruments


@dataclass
class OptionQuote:
    tradingsymbol: str
    strike: float
    option_type: str  # CE or PE
    expiry: date
    ltp: float
    lot_size: int
    cost_inr: float
    moneyness: str  # ATM / ITM / OTM


@dataclass
class AtmContracts:
    strike: float
    expiry: date
    ce_symbol: str
    pe_symbol: str
    ce_token: int
    pe_token: int


_BNF_OPT_CACHE: list[dict] | None = None
_BNF_OPT_CACHE_TS: float = 0.0
_BNF_OPT_CACHE_TTL = 3600.0  # refresh hourly
_BNF_OPT_DISK = Path(__file__).resolve().parents[1] / "data" / "kite" / "instruments_bnf_opt.joblib"


def _load_bnf_options(kite) -> list[dict]:
    global _BNF_OPT_CACHE, _BNF_OPT_CACHE_TS
    now = time.time()
    if _BNF_OPT_CACHE is not None and (now - _BNF_OPT_CACHE_TS) < _BNF_OPT_CACHE_TTL:
        return _BNF_OPT_CACHE

    rows: list[dict] | None = None
    try:
        rows = [
            i
            for i in get_nfo_instruments(kite)
            if i.get("name") == "BANKNIFTY"
            and i.get("instrument_type") in ("CE", "PE")
            and i.get("segment") == "NFO-OPT"
        ]
    except Exception as last_err:
        if _BNF_OPT_DISK.exists():
            try:
                import joblib

                rows = list(joblib.load(_BNF_OPT_DISK))
                print(f"  using disk instruments cache ({len(rows)} CE/PE)")
            except Exception:
                rows = None
        if rows is None:
            raise RuntimeError(f"Failed to load BANKNIFTY options: {last_err}") from last_err

    try:
        import joblib

        _BNF_OPT_DISK.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(rows, _BNF_OPT_DISK)
    except Exception:
        pass

    _BNF_OPT_CACHE = rows
    _BNF_OPT_CACHE_TS = now
    return rows


def nearest_expiry_options(kite, weekly: bool = True) -> date:
    """Pick nearest weekly (Wed) or monthly expiry."""
    opts = _load_bnf_options(kite)
    expiries = sorted({i["expiry"] for i in opts})
    today = date.today()
    future = [e for e in expiries if e >= today]
    if not future:
        raise RuntimeError("No future BANKNIFTY option expiries found")
    if weekly:
        return future[0]
    month = today.month
    year = today.year
    month_expiries = [e for e in future if e.month == month and e.year == year]
    return month_expiries[-1] if month_expiries else future[-1]


def list_bnf_option_contracts(
    kite,
    max_expiries: int | None = 1,
    expiry: date | None = None,
    strike_lo: float | None = None,
    strike_hi: float | None = None,
) -> list[dict]:
    """
    All listed BANKNIFTY CE/PE contracts (optionally filtered by expiry / strike band).

    max_expiries=1 → nearest weekly only; None → every listed expiry.
    """
    opts = _load_bnf_options(kite)
    if expiry is not None:
        selected_expiries = {expiry}
    else:
        today = date.today()
        future = sorted({i["expiry"] for i in opts if i["expiry"] >= today})
        if not future:
            raise RuntimeError("No future BANKNIFTY option expiries found")
        if max_expiries is None:
            selected_expiries = set(future)
        else:
            selected_expiries = set(future[: max(1, int(max_expiries))])

    out: list[dict] = []
    for row in opts:
        if row["expiry"] not in selected_expiries:
            continue
        strike = float(row["strike"])
        if strike_lo is not None and strike < strike_lo:
            continue
        if strike_hi is not None and strike > strike_hi:
            continue
        out.append(
            {
                "tradingsymbol": row["tradingsymbol"],
                "instrument_token": int(row["instrument_token"]),
                "expiry": row["expiry"],
                "strike": strike,
                "option_type": row["instrument_type"],
                "lot_size": int(row.get("lot_size") or TRADING["lot_size"]),
            }
        )
    out.sort(key=lambda r: (r["expiry"], r["strike"], r["option_type"]))
    return out


def atm_strike(spot: float, step: int = 100) -> float:
    """Round spot to nearest Bank Nifty strike (100 pt steps)."""
    return round(spot / step) * step


def resolve_atm_contracts(
    kite,
    spot: float,
    expiry: date | None = None,
    strike_step: int = 100,
) -> AtmContracts | None:
    """Resolve ATM CE + PE instrument tokens for nearest expiry."""
    expiry = expiry or nearest_expiry_options(kite)
    strike = atm_strike(spot, strike_step)
    opts = _load_bnf_options(kite)
    ce_row = pe_row = None
    for row in opts:
        if row["expiry"] != expiry or float(row["strike"]) != float(strike):
            continue
        if row["instrument_type"] == "CE":
            ce_row = row
        elif row["instrument_type"] == "PE":
            pe_row = row
    if not ce_row or not pe_row:
        return None
    return AtmContracts(
        strike=strike,
        expiry=expiry,
        ce_symbol=ce_row["tradingsymbol"],
        pe_symbol=pe_row["tradingsymbol"],
        ce_token=int(ce_row["instrument_token"]),
        pe_token=int(pe_row["instrument_token"]),
    )


def _moneyness(spot: float, strike: float, opt_type: str) -> str:
    diff = spot - strike
    if abs(diff) <= 100:
        return "ATM"
    if opt_type == "CE":
        return "ITM" if diff > 100 else "OTM"
    return "ITM" if diff < -100 else "OTM"


def _option_candles_to_rows(pipeline_symbol: str, candles: list) -> pd.DataFrame:
    """Convert Kite option candles to long-format rows (reuse kite_client shape)."""
    from src.kite_client import _candles_to_rows

    return _candles_to_rows(pipeline_symbol, candles)


def fetch_atm_option_bars(
    kite,
    start: datetime,
    end: datetime,
    spot: float | None = None,
    pause_sec: float = 0.35,
) -> tuple[pd.DataFrame, AtmContracts | None]:
    """
    Fetch 1m OHLCV (+ OI) for current ATM CE and PE.
    Returns (dataframe with BANKNIFTY_ATM_CE / BANKNIFTY_ATM_PE symbols, contracts).
    """
    if spot is None:
        fut_sym, _ = find_banknifty_fut_token(kite)
        spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])

    contracts = resolve_atm_contracts(kite, spot)
    if contracts is None:
        return pd.DataFrame(), None

    frames: list[pd.DataFrame] = []
    pairs = [
        (OPTION_SYMBOLS[0], contracts.ce_token),
        (OPTION_SYMBOLS[1], contracts.pe_token),
    ]
    for pipeline_sym, token in pairs:
        try:
            candles = kite.historical_data(token, start, end, interval="minute")
            part = _option_candles_to_rows(pipeline_sym, candles)
            if not part.empty:
                frames.append(part)
        except Exception:
            continue
        time.sleep(pause_sec)

    if not frames:
        return pd.DataFrame(), contracts
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]), contracts


def fetch_atm_options_rolling(
    kite,
    bnf_df: pd.DataFrame,
    start: datetime,
    end: datetime,
    pause_sec: float = 0.45,
) -> pd.DataFrame:
    """
    Fetch ATM CE/PE history with weekly strike roll.
    Uses BNF 1m closes to pick ATM strike at the start of each expiry week.
    """
    if bnf_df.empty:
        return pd.DataFrame()

    bnf = bnf_df.loc[bnf_df["symbol"] == "BANKNIFTY_FUT"].copy()
    if bnf.empty:
        return pd.DataFrame()

    bnf["date"] = pd.to_datetime(bnf["timestamp"]).dt.date
    opts = _load_bnf_options(kite)
    expiries = sorted({i["expiry"] for i in opts if i["expiry"] >= start.date()})
    if not expiries:
        return pd.DataFrame()

    all_frames: list[pd.DataFrame] = []
    for expiry in expiries:
        if expiry < start.date():
            continue
        week_start = max(start.date(), expiry - timedelta(days=6))
        week_end = min(end.date(), expiry)
        week_bnf = bnf.loc[
            (bnf["date"] >= week_start) & (bnf["date"] <= week_end)
        ]
        if week_bnf.empty:
            continue
        spot = float(week_bnf.iloc[0]["close"])
        contracts = resolve_atm_contracts(kite, spot, expiry=expiry)
        if contracts is None:
            continue

        w_start = datetime.combine(week_start, datetime.min.time()).replace(
            hour=9, minute=15
        )
        w_end = datetime.combine(week_end, datetime.min.time()).replace(
            hour=15, minute=30
        )
        part, _ = fetch_atm_option_bars(kite, w_start, w_end, spot=spot, pause_sec=pause_sec)
        if not part.empty:
            all_frames.append(part)
            print(
                f"    options {expiry} strike {contracts.strike:.0f}: "
                f"{len(part):,} rows"
            )

    if not all_frames:
        return pd.DataFrame()
    out = pd.concat(all_frames, ignore_index=True)
    return out.drop_duplicates(subset=["timestamp", "symbol"], keep="last").sort_values(
        ["timestamp", "symbol"]
    )


def quote_option(
    kite,
    strike: float,
    option_type: str,
    expiry: date | None = None,
    spot: float | None = None,
) -> OptionQuote | None:
    """Fetch LTP for one BANKNIFTY CE/PE contract."""
    opts = _load_bnf_options(kite)
    expiry = expiry or nearest_expiry_options(kite)
    matches = [
        i
        for i in opts
        if i["expiry"] == expiry
        and float(i["strike"]) == float(strike)
        and i["instrument_type"] == option_type
    ]
    if not matches:
        return None

    row = matches[0]
    sym = row["tradingsymbol"]
    lot = int(row.get("lot_size") or TRADING["lot_size"])

    if spot is None:
        fut_sym, _ = find_banknifty_fut_token(kite)
        ltp_map = kite.ltp([f"NFO:{sym}", f"NFO:{fut_sym}"])
        spot = float(ltp_map[f"NFO:{fut_sym}"]["last_price"])
    else:
        ltp_map = kite.ltp([f"NFO:{sym}"])

    premium = float(ltp_map[f"NFO:{sym}"]["last_price"])
    return OptionQuote(
        tradingsymbol=sym,
        strike=float(strike),
        option_type=option_type,
        expiry=expiry,
        ltp=premium,
        lot_size=lot,
        cost_inr=premium * lot,
        moneyness=_moneyness(spot, float(strike), option_type),
    )


def quote_atm_pair(kite, spot: float | None = None) -> dict:
    """Live LTP for ATM CE + PE — used in predict_live output."""
    if spot is None:
        fut_sym, _ = find_banknifty_fut_token(kite)
        spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])

    contracts = resolve_atm_contracts(kite, spot)
    if contracts is None:
        return {}

    ce = quote_option(kite, contracts.strike, "CE", expiry=contracts.expiry, spot=spot)
    pe = quote_option(kite, contracts.strike, "PE", expiry=contracts.expiry, spot=spot)
    return {
        "strike": contracts.strike,
        "expiry": contracts.expiry,
        "ce_symbol": contracts.ce_symbol,
        "pe_symbol": contracts.pe_symbol,
        "ce_ltp": ce.ltp if ce else None,
        "pe_ltp": pe.ltp if pe else None,
        "ce_cost": ce.cost_inr if ce else None,
        "pe_cost": pe.cost_inr if pe else None,
    }


def capital_report(
    balance_inr: float = 5000,
    strikes: list[float] | None = None,
) -> dict:
    """Show CE/PE cost for strikes around spot."""
    kite = get_kite()
    fut_sym, _ = find_banknifty_fut_token(kite)
    spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])
    expiry = nearest_expiry_options(kite)
    atm = atm_strike(spot)

    if strikes is None:
        strikes = [atm - 200, atm, atm + 200, atm + 800]

    quotes: list[OptionQuote] = []
    for strike in strikes:
        for opt_type in ("CE", "PE"):
            q = quote_option(kite, strike, opt_type, expiry=expiry, spot=spot)
            if q:
                quotes.append(q)

    affordable = [q for q in quotes if q.cost_inr <= balance_inr]
    directional = {
        "BUY_signal": next(
            (q for q in quotes if q.strike == atm and q.option_type == "CE"), None
        ),
        "SELL_signal": next(
            (q for q in quotes if q.strike == atm and q.option_type == "PE"), None
        ),
    }

    return {
        "fut_symbol": fut_sym,
        "spot_approx": spot,
        "atm_strike": atm,
        "expiry": expiry,
        "balance_inr": balance_inr,
        "lot_size": TRADING["lot_size"],
        "quotes": quotes,
        "affordable_1_lot": affordable,
        "directional_atm": directional,
    }


def merge_option_history_into(
    base_path: str,
    option_df: pd.DataFrame,
    out_path: str | None = None,
) -> Path:
    """Append option rows to kite history CSV and dedupe."""
    base = Path(base_path)
    if not base.exists():
        raise FileNotFoundError(base)
    base_df = pd.read_csv(base, parse_dates=["timestamp"])
    if option_df.empty:
        return base
    combined = pd.concat([base_df, option_df], ignore_index=True)
    combined = combined.sort_values(["symbol", "timestamp"])
    combined = combined.drop_duplicates(subset=["symbol", "timestamp"], keep="last")
    dest = Path(out_path) if out_path else base
    combined.to_csv(dest, index=False)
    print(f"Merged options -> {dest} ({len(combined):,} total rows)")
    return dest
