"""Monitor live Bank Nifty until market close; alert + multi-capital paper sim."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass


def _log(msg: str) -> None:
    print(msg, flush=True)


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import LIVE_ORDERS, MICRO_EXIT, MONITOR, PAPER_AUTO, PAPER_CAPITALS, TRADING
from src.alerts import format_poll_line, log_signal, send_trade_alert, should_alert
from src.kite_orders import (
    format_order_event,
    live_orders_enabled,
    place_option_buy,
    place_option_sell,
)
from src.kite_stream import (
    bank_tick_snapshot,
    get_bnf_ltp,
    get_option_ltp,
    start_panel_stream,
    stop_bnf_ltp_stream,
    stream_active,
    subscribe_option_symbol,
    unsubscribe_option_symbol,
)
from src.micro_exit import check_micro_exit, format_micro_status
from src.live_predict import (
    DEFAULT_MERGED,
    DEFAULT_MODEL_PATH,
    predict_live,
    train_live_model,
)
from src.market_hours import (
    is_market_session,
    is_tradable_window,
    seconds_until_market_close,
    session_status,
)
from src.paper_auto import (
    format_auto_event,
    get_open_mode,
    get_open_option_symbol,
    has_open_position,
    try_open_position,
    update_positions,
)
import src.paper_multi_capital as mcap
from src.paper_trader import format_resolved, queue_signal, resolve_paper_trades


def _position_mark_price(fallback_bnf: float) -> float | None:
    """Mark-to-market: option LTP in option mode, else BNF LTP."""
    if has_open_position() and get_open_mode() == "option":
        opt = get_open_option_symbol()
        if opt:
            px = get_option_ltp(opt)
            if px is not None:
                return px
    ltp = get_bnf_ltp()
    return ltp if ltp is not None else fallback_bnf


def _mcap_prices() -> dict[str, float]:
    prices: dict[str, float] = {}
    for sym in mcap.open_option_symbols():
        px = get_option_ltp(sym)
        if px is None or px <= 0:
            # REST fallback via kite LTP if WS miss
            try:
                from src.kite_client import get_kite

                q = get_kite().ltp([f"NFO:{sym}"])
                px = float(q[f"NFO:{sym}"]["last_price"])
            except Exception:
                px = None
        if px is not None and px > 0:
            prices[sym] = float(px)
    return prices


def _on_mcap_events(events: list[dict]) -> None:
    for ev in events:
        msg = mcap.format_event(ev)
        if msg:
            _log(msg)
        if ev.get("action") == "OPEN":
            opt = ev.get("option_symbol") or ""
            if opt and subscribe_option_symbol(opt):
                _log(f"  WebSocket subscribed: {opt}")
        elif ev.get("action") == "CLOSE":
            opt = ev.get("option_symbol") or ""
            # Keep subscribed if another book still holds it
            if opt and opt not in mcap.open_option_symbols():
                unsubscribe_option_symbol(opt)


def _update_mcap(log_status: bool = False) -> None:
    if not mcap.enabled():
        return
    closed = mcap.update_all(_mcap_prices())
    if closed:
        _on_mcap_events(closed)
    if log_status and mcap.any_open():
        _log(mcap.status_line())


def _on_close_events(events: list[dict]) -> None:
    for ev in events:
        _log(format_auto_event(ev))
        opt = ev.get("option_symbol") or ""
        if opt:
            unsubscribe_option_symbol(opt)
        if live_orders_enabled() and opt and ev.get("action") == "CLOSE":
            order = place_option_sell(opt)
            msg = format_order_event(order)
            if msg:
                _log(msg)


def _check_micro_and_sl(paper_auto: bool, log_micro: bool = False) -> None:
    _update_mcap(log_status=log_micro)

    if not paper_auto or not has_open_position():
        return
    price = _position_mark_price(0.0)
    if price is None or price <= 0:
        return

    if MICRO_EXIT["enabled"]:
        for ev in check_micro_exit(price):
            _on_close_events([ev])
            return
        if log_micro:
            snap = bank_tick_snapshot(MICRO_EXIT["lookback_seconds"])
            if snap:
                _log(format_micro_status(snap, get_open_option_symbol()))

    if has_open_position():
        closed = update_positions(
            current_price=price,
            now=pd.Timestamp.now().tz_localize(None),
        )
        if closed:
            _on_close_events(closed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch live Bank Nifty until 15:30 IST; alert + multi-capital paper"
    )
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--merged-path", type=str, default=str(DEFAULT_MERGED))
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--confidence", type=float, default=TRADING["confidence_threshold"])
    parser.add_argument(
        "--alert-confidence",
        type=float,
        default=MONITOR["alert_confidence_threshold"],
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=MONITOR["poll_interval_seconds"],
        help="Full signal refresh seconds (default 30)",
    )
    parser.add_argument(
        "--fast-interval",
        type=int,
        default=MONITOR["fast_interval_seconds"],
        help="SL check seconds when in trade (default 5)",
    )
    parser.add_argument("--yahoo-only", action="store_true")
    parser.add_argument("--no-paper-auto", action="store_true")
    parser.add_argument("--no-multi-capital", action="store_true")
    parser.add_argument("--stop-loss", type=float, default=None)
    parser.add_argument(
        "--live-orders",
        action="store_true",
        help="Enable REAL Zerodha orders (overrides LIVE_ORDERS.enabled)",
    )
    args = parser.parse_args()
    paper_auto = not args.no_paper_auto
    if args.no_multi_capital:
        PAPER_CAPITALS["enabled"] = False

    if args.stop_loss is not None:
        if PAPER_AUTO.get("mode") == "option":
            PAPER_AUTO["stop_loss_premium_pct"] = args.stop_loss
        else:
            PAPER_AUTO["stop_loss_points"] = args.stop_loss
        PAPER_CAPITALS["stop_loss_premium_pct"] = args.stop_loss

    if args.live_orders:
        LIVE_ORDERS["enabled"] = True

    model = Path(args.model_path)
    merged = Path(args.merged_path)

    if args.train or not model.exists():
        if not merged.exists():
            print(f"Error: need merged data at {merged}")
            sys.exit(1)
        train_live_model(merged_path=merged, model_path=model)

    if not args.yahoo_only:
        if start_panel_stream():
            time.sleep(2)

    if mcap.enabled():
        mcap.ensure_books()

    _log("=" * 60)
    _log("BANK NIFTY LIVE MONITOR (full stack)")
    _log("=" * 60)
    _log(f"Entry signals  : every {args.interval}s (BNF + banks + CE/PE)")
    _log(f"Strike pick    : ATM +/- extended OTM for small capital")
    _log(f"Micro exit     : every {MONITOR['micro_interval_seconds']}s — banks + premium bleed")
    _log(f"WebSocket      : {'ON' if stream_active() else 'OFF'}")
    _log(f"Alert popup    : confidence >= {args.alert_confidence:.0%}")
    if mcap.enabled():
        caps = ", ".join(f"Rs{c:,.0f}" for c in mcap.balances())
        _log(f"Paper CAPITALS : {caps} (BUY CE / BUY PE, charges on)")
        _log(
            f"  entry gate  : models_agree + conf>={PAPER_CAPITALS.get('min_confidence', 0.15):.0%} "
            f"(not take_trade-only)"
        )
    if paper_auto:
        _log("Paper AUTO     : legacy single-book (STRONG/take_trade only)")
    if live_orders_enabled():
        _log("LIVE ORDERS    : ON — real Zerodha MARKET MIS orders")
    else:
        _log("LIVE ORDERS    : OFF (paper only)")
    _log("=" * 60)
    _log("")

    last_alert_key: str | None = None
    last_signal_time = 0.0

    try:
        while True:
            now = datetime.now()
            now_ts = time.time()
            in_trade = (paper_auto and has_open_position()) or mcap.any_open()
            micro_iv = MONITOR["micro_interval_seconds"]
            need_signal = (now_ts - last_signal_time) >= args.interval

            if in_trade:
                _check_micro_and_sl(paper_auto, log_micro=not need_signal)
                if not need_signal:
                    sleep_s = min(micro_iv, seconds_until_market_close(now))
                    time.sleep(max(1, sleep_s))
                    continue

            if not need_signal:
                sleep_s = min(
                    args.interval - (now_ts - last_signal_time),
                    seconds_until_market_close(now),
                )
                time.sleep(max(1, sleep_s))
                continue

            _log(f"[{now.strftime('%H:%M:%S')}] {session_status(now)}")

            if not is_market_session(now) or seconds_until_market_close(now) <= 0:
                if mcap.any_open():
                    _on_mcap_events(mcap.force_close_all(_mcap_prices(), "session_end"))
                _log("Market closed — monitor stopped.")
                break

            if not is_tradable_window(now):
                wait = min(30, max(15, seconds_until_market_close(now)))
                _log(f"  Outside tradable window. Next check in {wait}s...")
                time.sleep(wait)
                continue

            cache_ttl = (
                MONITOR["data_cache_in_trade_seconds"]
                if in_trade
                else MONITOR["data_cache_seconds"]
            )

            try:
                signal = predict_live(
                    model_path=model,
                    confidence=args.confidence,
                    quiet=True,
                    prefer_kite=not args.yahoo_only,
                    cache_ttl=cache_ttl,
                )
            except Exception as exc:
                _log(f"  Error: {exc}")
                time.sleep(args.fast_interval if in_trade else args.interval)
                continue

            last_signal_time = time.time()
            bnf_price = get_bnf_ltp()
            if bnf_price is None:
                bnf_price = signal.banknifty_close

            log_signal(signal)
            line = format_poll_line(signal)
            if stream_active() and bnf_price != signal.banknifty_close:
                line += f" | LTP {bnf_price:,.2f}"
            if signal.ce_ensemble or signal.pe_ensemble:
                line += f" | CE {signal.ce_ensemble:.0%} PE {signal.pe_ensemble:.0%}"
            _log(line)

            # Multi-capital live paper sim (primary)
            if mcap.enabled():
                _update_mcap()
                opened = mcap.try_open_all(signal)
                if opened:
                    _on_mcap_events(opened)
                _log(mcap.status_line())

            # Legacy single-book STRONG-only (optional)
            if paper_auto:
                mark = _position_mark_price(bnf_price)
                if mark is not None:
                    closed = update_positions(
                        current_price=mark,
                        now=pd.Timestamp.now().tz_localize(None),
                    )
                    if closed:
                        _on_close_events(closed)
                if not has_open_position():
                    opened = try_open_position(signal)
                    if opened:
                        _log(format_auto_event(opened))
                        opt = opened.get("option_symbol") or ""
                        if opt:
                            if subscribe_option_symbol(opt):
                                _log(f"  WebSocket subscribed: {opt}")
                        if live_orders_enabled() and opt:
                            order = place_option_buy(opt)
                            msg = format_order_event(order)
                            if msg:
                                _log(msg)

            queue_signal(signal)
            paper_msg = format_resolved(
                resolve_paper_trades(
                    current_price=bnf_price,
                    now=pd.Timestamp.now().tz_localize(None),
                )
            )
            if paper_msg:
                _log(paper_msg)

            if should_alert(signal, args.alert_confidence):
                alert_key = (
                    f"{signal.bar_time_ist}_{signal.lean_action}_"
                    f"{int(signal.confidence * 100)}"
                )
                if alert_key != last_alert_key:
                    last_alert_key = alert_key
                    send_trade_alert(signal)
            elif not in_trade:
                _log(
                    f"  -> no alert (confidence {signal.confidence:.1%} "
                    f"< {args.alert_confidence:.0%})"
                )

            if seconds_until_market_close(now) <= 60:
                if mcap.any_open():
                    _on_mcap_events(mcap.force_close_all(_mcap_prices(), "session_end"))
                _log("  Last minute of session — stopping.")
                break

            in_trade_after = (paper_auto and has_open_position()) or mcap.any_open()
            next_sleep = (
                MONITOR["micro_interval_seconds"]
                if in_trade_after
                else args.interval
            )
            next_sleep = min(next_sleep, seconds_until_market_close(now))
            _log(
                f"  Next {'micro/SL' if in_trade_after else 'signal'} check in "
                f"{int(next_sleep)}s..."
            )
            time.sleep(max(1, next_sleep))

    finally:
        try:
            if mcap.any_open():
                _on_mcap_events(mcap.force_close_all(_mcap_prices(), "shutdown"))
            mcap._write_summary()
        except Exception:
            pass
        stop_bnf_ltp_stream()

    _log("\nSession summary saved to output/live/")
    if mcap.enabled():
        _log(f"  Multi-capital trades : {mcap.TRADES_LOG}")
        _log(f"  Multi-capital status : {mcap.STATUS_LOG}")
        _log(f"  Multi-capital summary: {mcap.SUMMARY}")


if __name__ == "__main__":
    main()
