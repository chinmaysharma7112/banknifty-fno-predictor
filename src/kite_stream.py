"""Kite WebSocket tick stream — BNF FUT + 8 banks for micro exits."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass

from config import TARGET_SYMBOL
from src.kite_client import BANK_KITE_SYMBOLS, find_banknifty_fut_token, get_kite, kite_configured

_lock = threading.Lock()
_tick_history: dict[str, deque[tuple[float, float]]] = {}
_token_to_symbol: dict[int, str] = {}
_symbol_to_token: dict[str, int] = {}
_latest_ltp: float | None = None
_fut_symbol: str = ""
_ticker = None
_started = False
_MAX_TICKS = 600
_extra_option_tokens: set[int] = set()


def _load_keys() -> tuple[str, str]:
    from src.kite_client import _load_env

    _load_env()
    return os.environ.get("KITE_API_KEY", ""), os.environ.get("KITE_ACCESS_TOKEN", "")


def _record_tick(symbol: str, price: float, ts: float | None = None) -> None:
    global _latest_ltp
    ts = ts or time.time()
    with _lock:
        if symbol not in _tick_history:
            _tick_history[symbol] = deque(maxlen=_MAX_TICKS)
        _tick_history[symbol].append((ts, price))
        if symbol == TARGET_SYMBOL:
            _latest_ltp = price


def start_panel_stream() -> bool:
    """Stream BANKNIFTY FUT + 8 bank equities on WebSocket (~1 tick/sec each)."""
    global _ticker, _started, _fut_symbol, _token_to_symbol, _symbol_to_token

    if _started:
        return True
    if not kite_configured():
        return False

    api_key, access_token = _load_keys()
    if not api_key or not access_token:
        return False

    try:
        kite = get_kite()
        fut_sym, bnf_token = find_banknifty_fut_token(kite)
        _fut_symbol = fut_sym

        nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in kite.instruments("NSE")}
        tokens: list[int] = [bnf_token]
        _token_to_symbol = {bnf_token: TARGET_SYMBOL}
        _symbol_to_token = {TARGET_SYMBOL: bnf_token}

        for pipeline_sym, nse_sym in BANK_KITE_SYMBOLS.items():
            tok = nse.get(nse_sym)
            if tok:
                tokens.append(tok)
                _token_to_symbol[tok] = pipeline_sym
                _symbol_to_token[pipeline_sym] = tok

        # Also subscribe nearest ATM CE + PE for live premium ticks
        try:
            from src.kite_options import resolve_atm_contracts

            spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])
            atm = resolve_atm_contracts(kite, spot)
            if atm:
                tokens.extend([atm.ce_token, atm.pe_token])
                _token_to_symbol[atm.ce_token] = atm.ce_symbol
                _token_to_symbol[atm.pe_token] = atm.pe_symbol
                _symbol_to_token[atm.ce_symbol] = atm.ce_token
                _symbol_to_token[atm.pe_symbol] = atm.pe_token
        except Exception:
            pass

        from kiteconnect import KiteTicker

        kws = KiteTicker(api_key, access_token)

        def on_ticks(_ws, ticks):
            now = time.time()
            for tick in ticks:
                tok = int(tick.get("instrument_token", 0))
                sym = _token_to_symbol.get(tok)
                price = float(tick.get("last_price") or 0)
                if sym and price > 0:
                    _record_tick(sym, price, now)

        def on_connect(ws, _response):
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_LTP, tokens)

        def on_close(_ws, _code, _reason):
            global _started
            _started = False

        kws.on_ticks = on_ticks
        kws.on_connect = on_connect
        kws.on_close = on_close
        kws.connect(threaded=True)
        _ticker = kws
        _started = True
        return True
    except Exception:
        _started = False
        return False


def subscribe_option_symbol(tradingsymbol: str) -> bool:
    """Dynamically subscribe a CE/PE contract while in a trade."""
    global _ticker
    if not _started or _ticker is None or not tradingsymbol:
        return False
    with _lock:
        if tradingsymbol in _symbol_to_token:
            return True
    try:
        kite = get_kite()
        nfo = {
            i["tradingsymbol"]: int(i["instrument_token"])
            for i in kite.instruments("NFO")
            if i.get("name") == "BANKNIFTY"
        }
        tok = nfo.get(tradingsymbol)
        if not tok:
            return False
        with _lock:
            _token_to_symbol[tok] = tradingsymbol
            _symbol_to_token[tradingsymbol] = tok
            _extra_option_tokens.add(tok)
        _ticker.subscribe([tok])
        _ticker.set_mode(_ticker.MODE_LTP, [tok])
        return True
    except Exception:
        return False


def unsubscribe_option_symbol(tradingsymbol: str) -> None:
    if not _started or _ticker is None or not tradingsymbol:
        return
    with _lock:
        tok = _symbol_to_token.pop(tradingsymbol, None)
        if tok is not None:
            _token_to_symbol.pop(tok, None)
            _extra_option_tokens.discard(tok)
            _tick_history.pop(tradingsymbol, None)
        else:
            return
    try:
        _ticker.unsubscribe([tok])
    except Exception:
        pass


def get_option_ltp(tradingsymbol: str) -> float | None:
    return get_price(tradingsymbol)


def start_bnf_ltp_stream(on_tick=None) -> bool:
    """Backward compatible — starts full panel stream."""
    return start_panel_stream()


def stop_bnf_ltp_stream() -> None:
    global _ticker, _started
    if _ticker is not None:
        try:
            _ticker.close()
        except Exception:
            pass
    _ticker = None
    _started = False


def get_bnf_ltp() -> float | None:
    with _lock:
        return _latest_ltp


def fut_symbol() -> str:
    return _fut_symbol


def stream_active() -> bool:
    return _started


def get_price(symbol: str) -> float | None:
    with _lock:
        hist = _tick_history.get(symbol)
        if not hist:
            return None
        return hist[-1][1]


def return_over_seconds(symbol: str, seconds: float) -> float | None:
    """Pct return over lookback from tick buffer."""
    now = time.time()
    cutoff = now - seconds
    with _lock:
        hist = _tick_history.get(symbol)
        if not hist or len(hist) < 2:
            return None
        latest_price = hist[-1][1]
        old_price = None
        for ts, px in hist:
            if ts >= cutoff:
                old_price = px
                break
        if old_price is None:
            old_price = hist[0][1]
        if old_price <= 0:
            return None
        return (latest_price - old_price) / old_price


@dataclass
class TickSnapshot:
    bnf_return_pct: float
    banks_up: int
    banks_down: int
    banks_flat: int
    lookback_sec: float


def bank_tick_snapshot(lookback_sec: float = 15.0) -> TickSnapshot | None:
    """How many of 8 banks are ticking up/down vs lookback."""
    up = down = flat = 0
    bnf_ret = return_over_seconds(TARGET_SYMBOL, lookback_sec)

    for pipeline_sym in BANK_KITE_SYMBOLS:
        ret = return_over_seconds(pipeline_sym, lookback_sec)
        if ret is None:
            flat += 1
        elif ret > 0.00005:
            up += 1
        elif ret < -0.00005:
            down += 1
        else:
            flat += 1

    if bnf_ret is None:
        return None
    return TickSnapshot(
        bnf_return_pct=bnf_ret,
        banks_up=up,
        banks_down=down,
        banks_flat=flat,
        lookback_sec=lookback_sec,
    )
