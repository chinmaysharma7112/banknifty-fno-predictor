"""Live 1-second BankNifty FUT + all CE/PE recorder via Kite WebSocket."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import DATA_DIR, OPTION_1S_RECORD, TARGET_SYMBOL
from src.kite_client import find_banknifty_fut_token, get_kite, kite_configured
from src.kite_options import atm_strike, list_bnf_option_contracts
from src.market_hours import is_market_session, market_close_time

IST = ZoneInfo("Asia/Kolkata")
OUT_ROOT = DATA_DIR / "kite" / "options" / "1s"


@dataclass
class _Bar:
    open: float
    high: float
    low: float
    close: float
    ticks: int = 1
    oi: float = 0.0
    volume: float = 0.0


@dataclass
class Option1sRecorder:
    """Subscribe BNF FUT + CE/PE chain; emit 1s OHLCV rows to parquet parts."""

    interval_seconds: float = field(
        default_factory=lambda: float(OPTION_1S_RECORD["interval_seconds"])
    )
    max_expiries: int | None = field(
        default_factory=lambda: OPTION_1S_RECORD["max_expiries"]
    )
    flush_seconds: float = field(
        default_factory=lambda: float(OPTION_1S_RECORD["flush_seconds"])
    )
    forward_fill: bool = field(
        default_factory=lambda: bool(OPTION_1S_RECORD["forward_fill"])
    )
    ws_mode: str = field(default_factory=lambda: str(OPTION_1S_RECORD["ws_mode"]))
    include_fut: bool = field(
        default_factory=lambda: bool(OPTION_1S_RECORD["include_fut"])
    )
    strike_band: int | None = field(
        default_factory=lambda: OPTION_1S_RECORD.get("strike_band")
    )
    stop_at_close: bool = field(
        default_factory=lambda: bool(OPTION_1S_RECORD["stop_at_close"])
    )
    out_dir: Path | None = None

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _token_meta: dict[int, dict] = field(default_factory=dict, repr=False)
    _latest: dict[int, dict] = field(default_factory=dict, repr=False)
    _sec_bars: dict[int, _Bar] = field(default_factory=dict, repr=False)
    _pending_rows: list[dict] = field(default_factory=list, repr=False)
    _ticker: object | None = field(default=None, repr=False)
    _started: bool = field(default=False, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _fut_symbol: str = ""
    _fut_token: int = 0
    _day_dir: Path | None = field(default=None, repr=False)
    _rows_written: int = 0
    _last_flush_ts: float = 0.0
    _current_sec: int = 0

    def prepare(self) -> Path:
        if not kite_configured():
            raise RuntimeError("Kite not configured — set .env and run scripts/kite_login.py")

        kite = get_kite()
        fut_sym, fut_tok = find_banknifty_fut_token(kite)
        self._fut_symbol = fut_sym
        self._fut_token = fut_tok

        spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])
        atm = atm_strike(spot)
        strike_lo = strike_hi = None
        if self.strike_band is not None:
            band = int(self.strike_band) * 100
            strike_lo = atm - band
            strike_hi = atm + band

        contracts = list_bnf_option_contracts(
            kite,
            max_expiries=self.max_expiries,
            strike_lo=strike_lo,
            strike_hi=strike_hi,
        )
        if not contracts:
            raise RuntimeError("No BANKNIFTY CE/PE contracts matched filters")

        day = datetime.now(IST).strftime("%Y-%m-%d")
        root = Path(self.out_dir) if self.out_dir else OUT_ROOT
        self._day_dir = root / day
        self._day_dir.mkdir(parents=True, exist_ok=True)

        self._token_meta = {}
        if self.include_fut:
            self._token_meta[fut_tok] = {
                "tradingsymbol": fut_sym,
                "pipeline_symbol": TARGET_SYMBOL,
                "expiry": "",
                "strike": float("nan"),
                "option_type": "FUT",
                "lot_size": 15,
            }

        for row in contracts:
            tok = int(row["instrument_token"])
            self._token_meta[tok] = {
                "tradingsymbol": row["tradingsymbol"],
                "pipeline_symbol": row["tradingsymbol"],
                "expiry": str(row["expiry"]),
                "strike": float(row["strike"]),
                "option_type": row["option_type"],
                "lot_size": int(row["lot_size"]),
            }

        master = pd.DataFrame(
            [
                {
                    "instrument_token": tok,
                    **meta,
                    "fut_symbol": fut_sym,
                    "fut_spot_at_start": spot,
                    "atm_strike_at_start": atm,
                }
                for tok, meta in self._token_meta.items()
            ]
        )
        master_path = self._day_dir / "instruments.csv"
        master.to_csv(master_path, index=False)

        expiries = sorted(
            {c["expiry"] for c in contracts if isinstance(c["expiry"], date)}
        )
        print(f"FUT {fut_sym}  spot={spot:.2f}  ATM={atm:.0f}")
        print(f"Contracts: {len(contracts)} CE/PE  expiries={expiries}")
        print(f"Total tokens (incl FUT): {len(self._token_meta)}")
        print(f"Output -> {self._day_dir}")
        return self._day_dir

    def start_websocket(self) -> None:
        if self._started:
            return
        if not self._token_meta:
            self.prepare()

        from kiteconnect import KiteTicker

        from src.kite_client import _load_env

        _load_env()
        api_key = os.environ.get("KITE_API_KEY", "")
        access_token = os.environ.get("KITE_ACCESS_TOKEN", "")
        if not api_key or not access_token:
            raise RuntimeError("Missing KITE_API_KEY / KITE_ACCESS_TOKEN")

        tokens = list(self._token_meta.keys())
        mode_name = (self.ws_mode or "ltp").lower()

        kws = KiteTicker(api_key, access_token)

        def on_ticks(_ws, ticks):
            now = time.time()
            with self._lock:
                for tick in ticks:
                    tok = int(tick.get("instrument_token", 0))
                    if tok not in self._token_meta:
                        continue
                    price = float(tick.get("last_price") or 0)
                    if price <= 0:
                        continue
                    oi = float(tick.get("oi") or 0)
                    vol = float(tick.get("volume_traded") or tick.get("volume") or 0)
                    self._latest[tok] = {"ltp": price, "oi": oi, "volume": vol, "ts": now}
                    bar = self._sec_bars.get(tok)
                    if bar is None:
                        self._sec_bars[tok] = _Bar(
                            open=price, high=price, low=price, close=price, oi=oi, volume=vol
                        )
                    else:
                        bar.high = max(bar.high, price)
                        bar.low = min(bar.low, price)
                        bar.close = price
                        bar.ticks += 1
                        if oi > 0:
                            bar.oi = oi
                        if vol > 0:
                            bar.volume = vol

        def on_connect(ws, _response):
            ws.subscribe(tokens)
            mode = {
                "ltp": ws.MODE_LTP,
                "quote": ws.MODE_QUOTE,
                "full": ws.MODE_FULL,
            }.get(mode_name, ws.MODE_LTP)
            ws.set_mode(mode, tokens)
            print(f"WebSocket connected — subscribed {len(tokens)} tokens ({mode_name})")

        def on_error(_ws, code, reason):
            print(f"WebSocket error {code}: {reason}")

        def on_close(_ws, code, reason):
            self._started = False
            print(f"WebSocket closed {code}: {reason}")

        kws.on_ticks = on_ticks
        kws.on_connect = on_connect
        kws.on_error = on_error
        kws.on_close = on_close
        kws.connect(threaded=True)
        self._ticker = kws
        self._started = True
        time.sleep(1.5)

    def stop(self) -> None:
        self._stop.set()
        if self._ticker is not None:
            try:
                self._ticker.close()
            except Exception:
                pass
        self._ticker = None
        self._started = False
        self._emit_second(force=True)
        self.flush(force=True)

    def _emit_second(self, force: bool = False) -> None:
        """Close a 1s bucket into pending rows.

        Normal path: when wall-clock second advances, emit the closed second.
        force=True: emit whatever is in the current open bucket (shutdown).
        """
        now = time.time()
        sec = int(now)
        with self._lock:
            if self._current_sec <= 0:
                self._current_sec = sec
                return
            if not force and sec <= self._current_sec:
                return

            emit_sec = self._current_sec
            bars = dict(self._sec_bars)
            self._sec_bars = {}
            latest = {k: dict(v) for k, v in self._latest.items()}
            self._current_sec = sec if not force else emit_sec

        ts = datetime.fromtimestamp(emit_sec, tz=IST).replace(tzinfo=None)
        rows: list[dict] = []
        for tok, meta in self._token_meta.items():
            bar = bars.get(tok)
            last = latest.get(tok)
            if bar is not None:
                o, h, l, c = bar.open, bar.high, bar.low, bar.close
                ticks, oi, vol = bar.ticks, bar.oi, bar.volume
            elif self.forward_fill and last is not None:
                px = float(last["ltp"])
                o = h = l = c = px
                ticks = 0
                oi = float(last.get("oi") or 0)
                vol = float(last.get("volume") or 0)
            else:
                continue
            rows.append(
                {
                    "timestamp": ts,
                    "symbol": meta["pipeline_symbol"],
                    "tradingsymbol": meta["tradingsymbol"],
                    "option_type": meta["option_type"],
                    "strike": meta["strike"],
                    "expiry": meta["expiry"],
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "ticks": ticks,
                    "oi": oi,
                    "volume": vol,
                    "instrument_token": tok,
                }
            )

        if not rows:
            return
        with self._lock:
            self._pending_rows.extend(rows)

    def flush(self, force: bool = False) -> Path | None:
        now = time.time()
        with self._lock:
            if not self._pending_rows:
                return None
            if (
                not force
                and self._last_flush_ts
                and (now - self._last_flush_ts) < self.flush_seconds
            ):
                return None
            rows = self._pending_rows
            self._pending_rows = []
            self._last_flush_ts = now

        if self._day_dir is None:
            return None
        df = pd.DataFrame(rows)
        stamp = datetime.now(IST).strftime("%H%M%S")
        path = self._day_dir / f"part_{stamp}_{len(df)}.parquet"
        df.to_parquet(path, index=False)
        self._rows_written += len(df)
        print(
            f"  flushed {len(df):,} rows -> {path.name}  "
            f"(day total {self._rows_written:,})"
        )
        return path

    def run(self, max_seconds: float | None = None) -> Path:
        """Block until market close, max_seconds, or Ctrl+C."""
        day_dir = self.prepare()
        self.start_websocket()
        self._current_sec = int(time.time())
        self._last_flush_ts = time.time()
        self._stop.clear()

        t0 = time.time()
        print(
            f"Recording 1s bars (interval={self.interval_seconds}s, "
            f"flush={self.flush_seconds}s). Ctrl+C to stop."
        )
        try:
            while not self._stop.is_set():
                if max_seconds is not None and (time.time() - t0) >= max_seconds:
                    print("Reached --max-seconds; stopping.")
                    break
                if self.stop_at_close and not is_market_session():
                    now = datetime.now(IST)
                    if now.time() > market_close_time():
                        print("Market closed; stopping.")
                        break
                    # pre-open: wait without emitting empty bars forever
                    time.sleep(1.0)
                    continue

                # Align to wall-clock second boundary
                now = time.time()
                sleep_for = self.interval_seconds - (now % self.interval_seconds)
                if sleep_for < 0.001:
                    sleep_for = self.interval_seconds
                if self._stop.wait(timeout=sleep_for):
                    break
                self._emit_second()
                self.flush()
        except KeyboardInterrupt:
            print("\nInterrupted — flushing…")
        finally:
            self.stop()

        merged = self.merge_day()
        print(f"Done. Day dir: {day_dir}")
        if merged:
            print(f"Merged: {merged}")
        return day_dir

    def merge_day(self) -> Path | None:
        """Concat part_*.parquet into bnf_cepe_1s.parquet (+ fut file)."""
        if self._day_dir is None or not self._day_dir.exists():
            return None
        parts = sorted(self._day_dir.glob("part_*.parquet"))
        if not parts:
            return None
        frames = [pd.read_parquet(p) for p in parts]
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates(
            subset=["timestamp", "instrument_token"], keep="last"
        ).sort_values(["timestamp", "option_type", "strike", "symbol"])

        fut = df.loc[df["option_type"] == "FUT"].copy()
        opts = df.loc[df["option_type"] != "FUT"].copy()

        out_opts = self._day_dir / "bnf_cepe_1s.parquet"
        opts.to_parquet(out_opts, index=False)
        if not fut.empty:
            out_fut = self._day_dir / "bnf_fut_1s.parquet"
            fut.to_parquet(out_fut, index=False)
        return out_opts
