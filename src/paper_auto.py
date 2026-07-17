"""Simulated auto-trade on option premium (or FUT points fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pandas as pd

from config import PAPER_AUTO, TRADING
from src.live_predict import LiveSignal

AUTO_DIR = Path("output") / "live"
AUTO_LOG = AUTO_DIR / "paper_auto_orders.csv"
AUTO_SUMMARY = AUTO_DIR / "paper_auto_summary.txt"


@dataclass
class _OpenPosition:
    entry_time: pd.Timestamp
    entry_price: float  # option premium/unit OR BNF price
    side: str  # BUY=CE lean, SELL=PE lean
    stop_loss: float
    exit_deadline: pd.Timestamp
    confidence: float
    fut_symbol: str
    data_source: str
    option_symbol: str = ""
    option_premium: float = 0.0  # premium per unit at entry
    mode: str = "option"  # option | fut
    lot_size: int = 15


_open: _OpenPosition | None = None


def _header() -> str:
    return (
        "entry_time,exit_time,side,confidence,fut_symbol,option_symbol,mode,"
        "entry_price,exit_price,stop_loss,exit_reason,points,pnl_inr,"
        "brokerage_inr,net_pnl_inr,data_source\n"
    )


def has_open_position() -> bool:
    return _open is not None


def get_open_side() -> str | None:
    return _open.side if _open is not None else None


def get_open_option_symbol() -> str | None:
    if _open is None:
        return None
    return _open.option_symbol or None


def get_open_mode() -> str | None:
    return _open.mode if _open is not None else None


def get_open_entry_premium() -> float | None:
    if _open is None:
        return None
    return _open.option_premium if _open.mode == "option" else _open.entry_price


def try_open_position(signal: LiveSignal) -> dict | None:
    """
    Open simulated position on STRONG signal.
    Prefer option premium mode when recommended_option + LTP available.
    """
    global _open
    if _open is not None:
        return None
    if PAPER_AUTO["only_strong_signals"] and not signal.take_trade:
        return None
    if signal.lean_action not in ("BUY", "SELL"):
        return None

    opt_sym = getattr(signal, "recommended_option", "") or ""
    lot = TRADING["lot_size"]
    prem_unit = float(getattr(signal, "option_ltp", 0) or 0)
    if prem_unit <= 0:
        cost_lot = float(getattr(signal, "option_cost_inr", 0) or 0)
        prem_unit = cost_lot / lot if cost_lot > 0 else 0.0
    if prem_unit <= 0:
        if signal.lean_action == "BUY":
            prem_unit = float(getattr(signal, "ce_ltp", 0) or 0)
        else:
            prem_unit = float(getattr(signal, "pe_ltp", 0) or 0)

    want_option = PAPER_AUTO.get("mode", "option") == "option" and opt_sym and prem_unit > 0
    entry_ts = pd.Timestamp(signal.timestamp)

    if want_option:
        entry = prem_unit
        sl_pct = PAPER_AUTO.get("stop_loss_premium_pct", 0.40)
        stop = entry * (1.0 - sl_pct)
        mode = "option"
    else:
        sl_pts = PAPER_AUTO["stop_loss_points"]
        entry = signal.banknifty_close
        stop = entry - sl_pts if signal.lean_action == "BUY" else entry + sl_pts
        mode = "fut"

    _open = _OpenPosition(
        entry_time=entry_ts,
        entry_price=entry,
        side=signal.lean_action,
        stop_loss=stop,
        exit_deadline=entry_ts + timedelta(minutes=PAPER_AUTO["hold_minutes"]),
        confidence=signal.confidence,
        fut_symbol=signal.fut_symbol or "BANKNIFTY_FUT",
        data_source=signal.data_source,
        option_symbol=opt_sym,
        option_premium=prem_unit if want_option else 0.0,
        mode=mode,
        lot_size=lot,
    )
    return {
        "action": "OPEN",
        "side": signal.lean_action,
        "entry_price": entry,
        "stop_loss": stop,
        "confidence": signal.confidence,
        "fut_symbol": _open.fut_symbol,
        "option_symbol": opt_sym,
        "option_premium": _open.option_premium,
        "mode": mode,
    }


def _close_row(pos: _OpenPosition, exit_price: float, reason: str, now: pd.Timestamp) -> dict:
    if pos.mode == "option":
        # Always long the option (CE or PE) — profit if premium rises
        points = exit_price - pos.entry_price
    elif pos.side == "BUY":
        points = exit_price - pos.entry_price
    else:
        points = pos.entry_price - exit_price

    lot = pos.lot_size or TRADING["lot_size"]
    gross = points * lot
    brokerage = TRADING["brokerage_per_trade"]
    net = gross - brokerage
    return {
        "entry_time": str(pos.entry_time),
        "exit_time": str(now),
        "side": pos.side,
        "confidence": pos.confidence,
        "fut_symbol": pos.fut_symbol,
        "option_symbol": pos.option_symbol,
        "mode": pos.mode,
        "entry_price": pos.entry_price,
        "exit_price": exit_price,
        "stop_loss": pos.stop_loss,
        "exit_reason": reason,
        "points": points,
        "pnl_inr": gross,
        "brokerage_inr": brokerage,
        "net_pnl_inr": net,
        "data_source": pos.data_source,
    }


def force_close(current_price: float, reason: str) -> list[dict]:
    """Close open position immediately (micro flip / premium bleed / manual)."""
    global _open
    if _open is None:
        return []

    now = pd.Timestamp.now().tz_localize(None)
    row = _close_row(_open, current_price, reason, now)
    _append_auto_row(row)
    _write_auto_summary()
    _open = None
    return [{"action": "CLOSE", **row}]


def update_positions(
    current_price: float,
    now: pd.Timestamp | None = None,
) -> list[dict]:
    """Check stop-loss and time exit on open paper position."""
    global _open
    if _open is None:
        return []

    now = now or pd.Timestamp.now().tz_localize(None)
    pos = _open
    exit_reason: str | None = None

    if pos.mode == "option":
        # Long option: SL when premium falls to stop
        if current_price <= pos.stop_loss:
            exit_reason = "stop_loss"
        elif now >= pos.exit_deadline:
            exit_reason = "time_exit"
    elif pos.side == "BUY":
        if current_price <= pos.stop_loss:
            exit_reason = "stop_loss"
        elif now >= pos.exit_deadline:
            exit_reason = "time_exit"
    else:
        if current_price >= pos.stop_loss:
            exit_reason = "stop_loss"
        elif now >= pos.exit_deadline:
            exit_reason = "time_exit"

    if not exit_reason:
        return []

    row = _close_row(pos, current_price, exit_reason, now)
    _append_auto_row(row)
    _write_auto_summary()
    _open = None
    return [{"action": "CLOSE", **row}]


def _append_auto_row(row: dict) -> None:
    AUTO_DIR.mkdir(parents=True, exist_ok=True)
    if not AUTO_LOG.exists():
        AUTO_LOG.write_text(_header(), encoding="utf-8")
    line = (
        f"{row['entry_time']},{row['exit_time']},{row['side']},"
        f"{row['confidence']:.4f},{row['fut_symbol']},"
        f"{row.get('option_symbol', '')},{row.get('mode', 'fut')},"
        f"{row['entry_price']:.2f},{row['exit_price']:.2f},{row['stop_loss']:.2f},"
        f"{row['exit_reason']},{row['points']:.2f},{row['pnl_inr']:.2f},"
        f"{row['brokerage_inr']:.2f},{row['net_pnl_inr']:.2f},{row['data_source']}\n"
    )
    with AUTO_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)


def _write_auto_summary() -> None:
    if not AUTO_LOG.exists():
        return
    df = pd.read_csv(AUTO_LOG)
    if df.empty:
        return
    n = len(df)
    wins = int((df["net_pnl_inr"] > 0).sum())
    total_pnl = df["net_pnl_inr"].sum()
    sl_hits = int((df["exit_reason"] == "stop_loss").sum())
    micro = int(df["exit_reason"].astype(str).str.startswith("micro_exit").sum())
    opt_n = int((df["mode"] == "option").sum()) if "mode" in df.columns else 0
    lines = [
        f"Paper auto trades : {n}",
        f"Option-mode trades: {opt_n}",
        f"Wins / losses     : {wins} / {n - wins}",
        f"Win rate          : {wins / n:.1%}" if n else "Win rate          : n/a",
        f"Total net PnL     : {total_pnl:,.0f} INR (simulated)",
        f"Stop-loss exits   : {sl_hits}",
        f"Micro bank exits  : {micro}",
        f"Lot size assumed  : {TRADING['lot_size']}",
    ]
    AUTO_SUMMARY.write_text("\n".join(lines), encoding="utf-8")


def format_auto_event(event: dict) -> str:
    if event.get("action") == "OPEN":
        opt = event.get("option_symbol") or ""
        mode = event.get("mode", "fut")
        if mode == "option" and opt:
            return (
                f"  PAPER AUTO OPEN {event['side']} {opt} @ premium {event['entry_price']:.2f} "
                f"(SL {event['stop_loss']:.2f}, conf {event['confidence']:.0%})"
            )
        opt_bit = f" -> {opt}" if opt else ""
        return (
            f"  PAPER AUTO OPEN {event['side']} @ {event['entry_price']:.0f}"
            f"{opt_bit} "
            f"(SL {event['stop_loss']:.0f}, conf {event['confidence']:.0%}) "
            f"[{event.get('fut_symbol', '')}]"
        )
    if event.get("action") == "CLOSE":
        sign = "+" if event["net_pnl_inr"] >= 0 else ""
        opt = event.get("option_symbol") or ""
        mode = event.get("mode", "fut")
        unit = "prem" if mode == "option" else "pts"
        opt_bit = f" {opt}" if opt else ""
        return (
            f"  PAPER AUTO CLOSE {event['side']}{opt_bit} @ {event['exit_price']:.2f} "
            f"({event['exit_reason']}) {event['points']:+.2f} {unit} "
            f"net {sign}{event['net_pnl_inr']:.0f} INR"
        )
    return ""
