"""Live multi-capital paper books — simulate CE/PE buys per starting balance."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import pandas as pd

from config import PAPER_CAPITALS, TRADING
from src.live_predict import LiveSignal
from src.strike_selector import pick_from_ranked, scan_ranked_strikes
from src.zerodha_charges import estimate_round_trip_at_entry

OUT_DIR = Path("output") / "live"
TRADES_LOG = OUT_DIR / "paper_multi_capital_trades.csv"
STATUS_LOG = OUT_DIR / "paper_multi_capital_status.csv"
SUMMARY = OUT_DIR / "paper_multi_capital_summary.txt"

LOT = int(TRADING["lot_size"])


@dataclass
class Pos:
    side: str  # BUY=CE lean, SELL=PE lean
    option_symbol: str
    strike: float
    entry_t: pd.Timestamp
    entry_px: float
    stop: float
    target: float
    deadline: pd.Timestamp
    lots: int
    conf: float
    cost_inr: float


@dataclass
class Book:
    capital: float
    cash: float
    pos: Pos | None = None
    trades: list[dict] = field(default_factory=list)
    cool_until: pd.Timestamp | None = None
    skipped: int = 0


_books: dict[float, Book] = {}
_started: bool = False


def enabled() -> bool:
    return bool(PAPER_CAPITALS.get("enabled", True))


def balances() -> list[float]:
    return [float(x) for x in PAPER_CAPITALS.get("balances", [1000, 5000, 10000, 25000, 50000])]


def ensure_books() -> dict[float, Book]:
    global _started
    for cap in balances():
        if cap not in _books:
            _books[cap] = Book(capital=cap, cash=cap)
    _started = True
    return _books


def open_option_symbols() -> list[str]:
    ensure_books()
    out = []
    for b in _books.values():
        if b.pos and b.pos.option_symbol:
            out.append(b.pos.option_symbol)
    return out


def any_open() -> bool:
    ensure_books()
    return any(b.pos is not None for b in _books.values())


def _entry_ok(signal: LiveSignal) -> bool:
    if signal.lean_action not in ("BUY", "SELL"):
        return False
    if PAPER_CAPITALS.get("require_models_agree", True) and not signal.models_agree:
        return False
    min_c = float(PAPER_CAPITALS.get("min_confidence", 0.15))
    return float(signal.confidence) >= min_c


def _lots_for(cash: float, cost_1lot: float) -> int:
    if cost_1lot <= 0 or cost_1lot > cash:
        return 0
    deploy = cash * float(PAPER_CAPITALS.get("cash_deploy_frac", 0.80))
    lots = int(deploy // cost_1lot)
    if lots < 1:
        lots = 1  # always allow 1 lot if premium fits in cash
    return max(0, min(lots, int(PAPER_CAPITALS.get("max_lots", 50))))


def pick_fit(ranked, cash: float):
    """Best-scoring strike that can fit at least 1 lot in cash."""
    for p in ranked:
        if p.cost_inr <= cash and _lots_for(cash, p.cost_inr) >= 1:
            return p
    return None


def try_open_all(signal: LiveSignal) -> list[dict]:
    """Open a paper option long per capital that can afford a strike."""
    if not enabled():
        return []
    ensure_books()
    if not _entry_ok(signal):
        return []

    now = pd.Timestamp(signal.timestamp).tz_localize(None) if getattr(signal.timestamp, "tzinfo", None) else pd.Timestamp(signal.timestamp)
    events: list[dict] = []
    pred_up = 1 if signal.lean_action == "BUY" else 0
    spot = float(signal.banknifty_close)
    hold = int(PAPER_CAPITALS.get("hold_minutes", 5))
    sl_pct = float(PAPER_CAPITALS.get("stop_loss_premium_pct", 0.40))
    tp_pct = float(PAPER_CAPITALS.get("take_profit_premium_pct", 0.30))

    try:
        ranked = scan_ranked_strikes(
            pred_up,
            float(signal.confidence),
            spot=spot,
            strikes_each_side=40,
            min_premium=15.0,
            min_oi=50.0,
        )
    except Exception as exc:
        return [
            {
                "action": "SKIP",
                "capital": cap,
                "reason": f"chain_error:{type(exc).__name__}",
            }
            for cap in _books
        ]
    cheapest = min((p.cost_inr for p in ranked), default=None)

    for cap, book in sorted(_books.items()):
        if book.pos is not None:
            continue
        if book.cool_until is not None and now < book.cool_until:
            continue

        pick = pick_fit(ranked, book.cash)
        if pick is None:
            book.skipped += 1
            events.append(
                {
                    "action": "SKIP",
                    "capital": cap,
                    "reason": "none_affordable" if ranked else "empty_chain",
                    "cheapest": cheapest,
                }
            )
            continue

        cost = float(pick.cost_inr)
        prem = float(pick.ltp)
        sym = str(pick.tradingsymbol)
        lots = _lots_for(book.cash, cost)

        deploy = cost * lots
        book.cash -= deploy
        book.pos = Pos(
            side=signal.lean_action,
            option_symbol=sym,
            strike=float(pick.strike),
            entry_t=now,
            entry_px=prem,
            stop=prem * (1.0 - sl_pct),
            target=prem * (1.0 + tp_pct),
            deadline=now + timedelta(minutes=hold),
            lots=lots,
            conf=float(signal.confidence),
            cost_inr=deploy,
        )
        events.append(
            {
                "action": "OPEN",
                "capital": cap,
                "side": signal.lean_action,
                "option_symbol": sym,
                "entry_price": prem,
                "lots": lots,
                "cost_inr": deploy,
                "cash_left": round(book.cash, 2),
                "stop": book.pos.stop,
                "target": book.pos.target,
                "reason": pick.reason,
            }
        )
    return events


def update_all(
    price_by_symbol: dict[str, float],
    now: pd.Timestamp | None = None,
) -> list[dict]:
    """Mark open positions; exit on SL / TP / time."""
    if not enabled():
        return []
    ensure_books()
    now = now or pd.Timestamp.now().tz_localize(None)
    cool = int(PAPER_CAPITALS.get("cooldown_minutes", 3))
    events: list[dict] = []

    for cap, book in sorted(_books.items()):
        pos = book.pos
        if pos is None:
            continue
        px = price_by_symbol.get(pos.option_symbol)
        if px is None or px <= 0:
            continue

        reason: str | None = None
        if px <= pos.stop:
            reason = "stop_loss"
        elif px >= pos.target:
            reason = "take_profit"
        elif now >= pos.deadline:
            reason = "time_exit"
        if not reason:
            continue

        events.append(_close_book(book, px, reason, now, cool))
    return events


def force_close_all(
    price_by_symbol: dict[str, float],
    reason: str = "session_end",
) -> list[dict]:
    ensure_books()
    now = pd.Timestamp.now().tz_localize(None)
    events = []
    for book in _books.values():
        if book.pos is None:
            continue
        px = price_by_symbol.get(book.pos.option_symbol)
        if px is None or px <= 0:
            px = book.pos.entry_px
        events.append(_close_book(book, float(px), reason, now, 0))
    return events


def _close_book(
    book: Book,
    exit_px: float,
    reason: str,
    now: pd.Timestamp,
    cool_min: int,
) -> dict:
    pos = book.pos
    assert pos is not None
    points = exit_px - pos.entry_px
    qty = pos.lots * LOT
    gross = points * qty
    turnover_entry = pos.entry_px * qty
    turnover_exit = exit_px * qty
    charges = estimate_round_trip_at_entry(turnover_entry)
    # estimate_round_trip uses entry; add a bit for exit asymmetry if needed —
    # function already models round trip at entry premium level.
    proceeds = exit_px * qty
    book.cash += proceeds - charges
    net = book.cash  # for row we store trade net
    trade_net = gross - charges
    row = {
        "action": "CLOSE",
        "capital": book.capital,
        "side": pos.side,
        "option_symbol": pos.option_symbol,
        "entry_time": str(pos.entry_t),
        "exit_time": str(now),
        "entry_price": pos.entry_px,
        "exit_price": exit_px,
        "lots": pos.lots,
        "exit_reason": reason,
        "gross_pnl": round(gross, 2),
        "charges": round(charges, 2),
        "net_pnl": round(trade_net, 2),
        "cash": round(book.cash, 2),
        "pnl_vs_start": round(book.cash - book.capital, 2),
        "confidence": pos.conf,
    }
    book.trades.append(row)
    _append_trade(row)
    book.pos = None
    if cool_min > 0:
        book.cool_until = now + timedelta(minutes=cool_min)
    _write_status()
    _write_summary()
    return row


def _append_trade(row: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        "capital",
        "side",
        "option_symbol",
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "lots",
        "exit_reason",
        "gross_pnl",
        "charges",
        "net_pnl",
        "cash",
        "pnl_vs_start",
        "confidence",
    ]
    if not TRADES_LOG.exists():
        TRADES_LOG.write_text(",".join(cols) + "\n", encoding="utf-8")
    line = ",".join(str(row.get(c, "")) for c in cols) + "\n"
    with TRADES_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)


def _write_status() -> None:
    ensure_books()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for cap, b in sorted(_books.items()):
        rows.append(
            {
                "capital": cap,
                "cash": round(b.cash, 2),
                "pnl": round(b.cash - cap, 2),
                "pnl_pct": round(100.0 * (b.cash - cap) / cap, 2) if cap else 0.0,
                "trades": len(b.trades),
                "open": b.pos.option_symbol if b.pos else "",
                "lots": b.pos.lots if b.pos else 0,
                "skipped": b.skipped,
            }
        )
    pd.DataFrame(rows).to_csv(STATUS_LOG, index=False)


def _write_summary() -> None:
    ensure_books()
    lines = [
        "LIVE MULTI-CAPITAL PAPER (direction entries, Zerodha-style charges)",
        f"Balances: {', '.join(f'Rs{c:,.0f}' for c in balances())}",
        "",
    ]
    for cap, b in sorted(_books.items()):
        wins = sum(1 for t in b.trades if t.get("net_pnl", 0) > 0)
        n = len(b.trades)
        lines.append(
            f"Rs{cap:>7,.0f}  cash={b.cash:>10,.2f}  pnl={b.cash - cap:>+9,.2f} "
            f"({100*(b.cash-cap)/cap:+.1f}%)  trades={n} wins={wins} "
            f"open={b.pos.option_symbol if b.pos else '-'} skipped={b.skipped}"
        )
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")


def status_line() -> str:
    ensure_books()
    parts = []
    for cap, b in sorted(_books.items()):
        tag = f"{b.pos.option_symbol}x{b.pos.lots}" if b.pos else "FLAT"
        parts.append(f"{int(cap)/1000:g}k:{b.cash - b.capital:+.0f}/{tag}")
    return "  PAPER CAPS  " + " | ".join(parts)


def format_event(ev: dict) -> str:
    cap = ev.get("capital", 0)
    if ev.get("action") == "OPEN":
        return (
            f"  PAPER Rs{cap:,.0f} OPEN {ev['side']} {ev['option_symbol']} "
            f"x{ev['lots']} @ {ev['entry_price']:.2f} "
            f"(cost Rs{ev['cost_inr']:,.0f}, cash left Rs{ev['cash_left']:,.0f})"
        )
    if ev.get("action") == "CLOSE":
        sign = "+" if ev["net_pnl"] >= 0 else ""
        return (
            f"  PAPER Rs{cap:,.0f} CLOSE {ev['option_symbol']} "
            f"({ev['exit_reason']}) net {sign}{ev['net_pnl']:.0f} "
            f"cash Rs{ev['cash']:,.0f} (vs start {ev['pnl_vs_start']:+.0f})"
        )
    if ev.get("action") == "SKIP":
        why = ev.get("reason", "")
        extra = ""
        if ev.get("cheapest") is not None:
            extra = f" cheapest~Rs{ev['cheapest']:,.0f}"
        elif ev.get("cost") is not None:
            extra = f" cost Rs{ev['cost']:,.0f}"
        return f"  PAPER Rs{cap:,.0f} SKIP ({why}{extra})"
    return ""
