"""Kite WebSocket + REST snapshot stream for BNF fut, banks, ATM options."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from config import (
    ATM_STRIKE_OFFSETS,
    BANK_NSE_SYMBOLS,
    NIFTY50_BUFFER,
    NIFTY50_NSE,
    RING_SEED_MINUTES,
    SUBSCRIBE_NIFTY50,
    TARGET_FUT,
)
from src.bars import MarketBuffers
from src.kite_client import (
    find_banknifty_fut_token,
    get_kite,
    kite_configured,
    resolve_atm_option_tokens,
    resolve_bank_tokens,
    resolve_nifty50_token,
)
from src.recorder import ParquetRecorder

log = logging.getLogger(__name__)


@dataclass
class StreamState:
    buffers: MarketBuffers = field(default_factory=MarketBuffers)
    recorder: ParquetRecorder = field(default_factory=ParquetRecorder)
    token_to_symbol: dict[int, str] = field(default_factory=dict)
    option_meta: dict[str, dict] = field(default_factory=dict)  # key -> meta
    option_quotes: dict[str, dict] = field(default_factory=dict)  # key -> bid/ask/oi/ltp
    fut_symbol: str = ""
    fut_token: int = 0
    lot_size: int = 15
    started: bool = False
    _ticker: object | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _last_option_refresh: float = 0.0


_state = StreamState()


def get_state() -> StreamState:
    return _state


def _on_ticks(ws, ticks) -> None:  # noqa: ANN001
    ts = time.time()
    for t in ticks:
        token = int(t["instrument_token"])
        sym = _state.token_to_symbol.get(token)
        if not sym:
            continue
        ltp = float(t.get("last_price") or 0)
        if ltp <= 0:
            continue
        _state.buffers.push(sym, ts, ltp)
        _state.recorder.record_tick(sym, ltp, ts=ts)

        # option quote fields if present
        if sym.startswith("CE_") or sym.startswith("PE_"):
            bid = float((t.get("depth") or {}).get("buy", [{}])[0].get("price") or 0) if t.get("depth") else 0.0
            ask = float((t.get("depth") or {}).get("sell", [{}])[0].get("price") or 0) if t.get("depth") else 0.0
            # fallback: use OHLC / buy/sell qty fields
            if not bid:
                bid = float(t.get("ohlc", {}).get("close") or ltp)
            if not ask:
                ask = ltp
            oi = float(t.get("oi") or 0)
            with _state._lock:
                _state.option_quotes[sym] = {
                    "ltp": ltp,
                    "bid": bid,
                    "ask": ask,
                    "oi": oi,
                    "ts": ts,
                }


def _on_connect(ws, response) -> None:  # noqa: ANN001
    tokens = list(_state.token_to_symbol.keys())
    if tokens:
        ws.subscribe(tokens)
        ws.set_mode(ws.MODE_FULL, tokens)
    log.info("KiteTicker connected, subscribed %d tokens", len(tokens))


def _on_error(ws, code, reason) -> None:  # noqa: ANN001
    log.warning("KiteTicker error %s: %s", code, reason)


def _on_close(ws, code, reason) -> None:  # noqa: ANN001
    log.info("KiteTicker closed %s: %s", code, reason)


def refresh_option_chain(spot: float | None = None) -> None:
    """Re-resolve ATM±offsets and update token map (call periodically)."""
    if not kite_configured():
        return
    kite = get_kite()
    if spot is None:
        spot = _state.buffers.latest_price(TARGET_FUT)
        if spot is None:
            try:
                key = f"NFO:{_state.fut_symbol}"
                spot = float(kite.ltp([key])[key]["last_price"])
            except Exception:
                return
    meta = resolve_atm_option_tokens(kite, float(spot), ATM_STRIKE_OFFSETS)
    with _state._lock:
        # remove old option tokens
        old_opt_tokens = [t for t, s in _state.token_to_symbol.items() if s.startswith(("CE_", "PE_"))]
        for t in old_opt_tokens:
            _state.token_to_symbol.pop(t, None)
        _state.option_meta = meta
        for key, m in meta.items():
            _state.token_to_symbol[m["token"]] = key
            _state.lot_size = int(m.get("lot_size") or _state.lot_size)
        _state._last_option_refresh = time.time()

    if _state._ticker is not None and meta:
        tokens = [m["token"] for m in meta.values()]
        try:
            _state._ticker.subscribe(tokens)
            _state._ticker.set_mode(_state._ticker.MODE_FULL, tokens)
        except Exception as e:
            log.warning("option resubscribe failed: %s", e)


def start_stream() -> bool:
    """Start WebSocket for BNF fut + banks + ATM options."""
    global _state
    if _state.started:
        return True
    if not kite_configured():
        return False

    import os

    from kiteconnect import KiteTicker

    from src.kite_client import _load_env

    _load_env()
    api_key = os.environ["KITE_API_KEY"]
    access_token = os.environ["KITE_ACCESS_TOKEN"]

    kite = get_kite()
    fut_sym, fut_tok = find_banknifty_fut_token(kite)
    banks = resolve_bank_tokens(kite)

    _state.fut_symbol = fut_sym
    _state.fut_token = fut_tok
    _state.token_to_symbol = {fut_tok: TARGET_FUT}
    for sym, tok in banks.items():
        _state.token_to_symbol[tok] = sym

    if SUBSCRIBE_NIFTY50:
        try:
            ntok = resolve_nifty50_token(kite)
            if ntok:
                _state.token_to_symbol[ntok] = NIFTY50_BUFFER
        except Exception as e:
            log.warning("NIFTY50 token resolve failed: %s", e)

    try:
        spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])
        refresh_option_chain(spot)
    except Exception as e:
        log.warning("initial option chain failed: %s", e)

    seeded = seed_buffers_from_kite_1m()
    if seeded == 0:
        log.warning("Ring buffer seed=0 — horizons FLAT until ~30s of live ticks")

    ticker = KiteTicker(api_key, access_token)
    ticker.on_ticks = _on_ticks
    ticker.on_connect = _on_connect
    ticker.on_error = _on_error
    ticker.on_close = _on_close
    _state._ticker = ticker
    _state.started = True

    # threaded=True keeps Twisted reactor off the worker-thread signal trap
    ticker.connect(threaded=True)
    time.sleep(1.5)
    return True


def poll_fut_ltp() -> float | None:
    """Cheap single-instrument LTP refresh for BANKNIFTY fut."""
    if not kite_configured() or not _state.fut_symbol:
        return None
    try:
        kite = get_kite()
        key = f"NFO:{_state.fut_symbol}"
        ltp = float(kite.ltp([key])[key]["last_price"])
        if ltp > 0:
            ts = time.time()
            _state.buffers.push(TARGET_FUT, ts, ltp)
            _state.recorder.record_tick(TARGET_FUT, ltp, ts=ts, kind="ltp")
            return ltp
    except Exception as e:
        log.warning("fut ltp failed: %s", e)
    return None


def poll_rest_snapshot() -> None:
    """Fallback / supplement: REST LTP for all mapped symbols."""
    if not kite_configured() or not _state.token_to_symbol:
        return
    kite = get_kite()
    # build exchange:symbol keys
    keys: list[str] = []
    key_to_sym: dict[str, str] = {}
    if _state.fut_symbol:
        k = f"NFO:{_state.fut_symbol}"
        keys.append(k)
        key_to_sym[k] = TARGET_FUT
    for tok, sym in _state.token_to_symbol.items():
        if sym == TARGET_FUT:
            continue
        if sym.startswith(("CE_", "PE_")):
            meta = _state.option_meta.get(sym)
            if meta:
                k = f"NFO:{meta['tradingsymbol']}"
                keys.append(k)
                key_to_sym[k] = sym
        elif sym == NIFTY50_BUFFER:
            k = f"NSE:{NIFTY50_NSE}"
            keys.append(k)
            key_to_sym[k] = sym
        else:
            k = f"NSE:{sym}"
            keys.append(k)
            key_to_sym[k] = sym
    if not keys:
        return
    try:
        quotes = kite.quote(keys)
    except Exception as e:
        log.warning("quote failed: %s", e)
        return
    ts = time.time()
    for k, q in quotes.items():
        sym = key_to_sym.get(k)
        if not sym:
            continue
        ltp = float(q.get("last_price") or 0)
        if ltp > 0:
            _state.buffers.push(sym, ts, ltp)
            _state.recorder.record_tick(sym, ltp, ts=ts, kind="quote")
        if sym.startswith(("CE_", "PE_")):
            depth = q.get("depth") or {}
            buy = (depth.get("buy") or [{}])
            sell = (depth.get("sell") or [{}])
            bid = float(buy[0].get("price") or 0) if buy else 0.0
            ask = float(sell[0].get("price") or 0) if sell else 0.0
            oi = float(q.get("oi") or 0)
            with _state._lock:
                _state.option_quotes[sym] = {
                    "ltp": ltp,
                    "bid": bid or ltp,
                    "ask": ask or ltp,
                    "oi": oi,
                    "ts": ts,
                }


def _candle_ts(candle: dict) -> float:
    d = candle.get("date")
    if isinstance(d, datetime):
        return d.timestamp()
    return datetime.fromisoformat(str(d).replace("Z", "+00:00")).timestamp()


def _candles_to_ticks(candles: list[dict]) -> list[tuple[float, float]]:
    """Expand 1m OHLC into ~1 Hz ticks (linear open→close within each bar)."""
    ticks: list[tuple[float, float]] = []
    for c in candles:
        t_end = _candle_ts(c)
        o = float(c.get("open") or c["close"])
        cl = float(c["close"])
        for s in range(60):
            ts = t_end - 59.0 + float(s)
            frac = s / 59.0 if s else 0.0
            px = o + (cl - o) * frac
            ticks.append((ts, px))
    return ticks


def seed_buffers_from_kite_1m(minutes: int | None = None) -> int:
    """
    Pre-fill ring buffers from Kite 1m history so 10s/20s/30s votes work on second 1.
    Returns total ticks pushed.
    """
    if not kite_configured():
        return 0
    minutes = minutes if minutes is not None else RING_SEED_MINUTES
    if minutes <= 0:
        return 0
    kite = get_kite()
    end = datetime.now()
    start = end - timedelta(minutes=minutes)
    pushed = 0

    def ingest(sym_key: str, token: int) -> None:
        nonlocal pushed
        try:
            candles = kite.historical_data(token, start, end, interval="minute")
        except Exception as e:
            log.warning("seed 1m failed %s: %s", sym_key, e)
            return
        if not candles:
            return
        for ts, px in _candles_to_ticks(candles):
            _state.buffers.push(sym_key, ts, px)
            pushed += 1

    try:
        _, fut_tok = find_banknifty_fut_token(kite)
        ingest(TARGET_FUT, fut_tok)
    except Exception as e:
        log.warning("seed fut failed: %s", e)

    for sym, tok in resolve_bank_tokens(kite).items():
        ingest(sym, tok)

    if SUBSCRIBE_NIFTY50:
        try:
            ntok = resolve_nifty50_token(kite)
            if ntok:
                ingest(NIFTY50_BUFFER, ntok)
        except Exception as e:
            log.warning("seed nifty failed: %s", e)

    if pushed:
        log.info("Seeded ring buffers from 1m history: %d ticks (~%d min)", pushed, minutes)
    return pushed


def _backfill_synthetic_history(minutes: int = 15) -> int:
    """Dry-run: backfill ~1 Hz synthetic ticks so horizons are not FLAT at t=0."""
    base_ts = time.time()
    pushed = 0
    _state.buffers.push(TARGET_FUT, base_ts, 52000.0)
    for ago in range(minutes * 60 - 1, 0, -1):
        ts = base_ts - float(ago)
        px = 52000.0 + 30.0 * math.sin(ago / 15.0)
        _state.buffers.push(TARGET_FUT, ts, px)
        pushed += 1
    for i, b in enumerate(BANK_NSE_SYMBOLS):
        for ago in range(minutes * 60 - 1, 0, -1):
            ts = base_ts - float(ago)
            px = 1000.0 + i * 10 + 2.0 * math.sin(ago / 15.0 + i * 0.1)
            _state.buffers.push(b, ts, px)
            pushed += 1
    for ago in range(minutes * 60 - 1, 0, -1):
        ts = base_ts - float(ago)
        _state.buffers.push(NIFTY50_BUFFER, ts, 24500.0 + 10.0 * math.sin(ago / 18.0))
        pushed += 1
    return pushed


def seed_dry_run(spot: float = 52000.0) -> None:
    """Synthetic buffers for --dry-run."""
    ts = time.time()
    _state.buffers.push(TARGET_FUT, ts, spot)
    _state.buffers.push(NIFTY50_BUFFER, ts, 24500.0)
    for i, b in enumerate(BANK_NSE_SYMBOLS):
        _state.buffers.push(b, ts, 1000.0 + i * 10)
    n = _backfill_synthetic_history(RING_SEED_MINUTES)
    log.info("Dry-run seeded %d synthetic ticks (~%d min)", n, RING_SEED_MINUTES)
    for off in ATM_STRIKE_OFFSETS:
        for itype in ("CE", "PE"):
            key = f"{itype}_{off}"
            prem = 200.0 - abs(off) * 20
            _state.buffers.push(key, ts, prem)
            _state.option_quotes[key] = {
                "ltp": prem,
                "bid": prem * 0.99,
                "ask": prem * 1.01,
                "oi": 5000,
                "ts": ts,
            }
            _state.option_meta[key] = {
                "tradingsymbol": f"DRY{itype}{off}",
                "token": 0,
                "strike": int(spot) + off * 100,
                "type": itype,
                "offset": off,
                "lot_size": 15,
            }
    _state.started = True
    _state.lot_size = 15
