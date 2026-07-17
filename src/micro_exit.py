"""Micro exit: bank flips + option premium bleed (seconds, not 2-min)."""

from __future__ import annotations

from config import MICRO_EXIT
from src.kite_stream import (
    TickSnapshot,
    bank_tick_snapshot,
    get_option_ltp,
    return_over_seconds,
)
from src.paper_auto import (
    force_close,
    get_open_mode,
    get_open_option_symbol,
    get_open_side,
    has_open_position,
)


def micro_exit_signal(side: str, snap: TickSnapshot) -> tuple[bool, str]:
    """
    Exit if banks flip against open position within lookback window.
    BUY (CE) + banks turning down -> sell CE
    SELL (PE) + banks turning up -> sell PE
    """
    min_against = MICRO_EXIT["min_banks_against"]
    bnf_thresh = MICRO_EXIT["bnf_move_pct"]

    if side == "BUY":
        if snap.banks_down >= min_against and snap.bnf_return_pct <= -bnf_thresh:
            return True, f"bank_flip_down ({snap.banks_down}/8 banks, BNF {snap.bnf_return_pct:.3%})"
        if snap.banks_down >= min_against + 1:
            return True, f"bank_flip_down ({snap.banks_down}/8 banks)"

    if side == "SELL":
        if snap.banks_up >= min_against and snap.bnf_return_pct >= bnf_thresh:
            return True, f"bank_flip_up ({snap.banks_up}/8 banks, BNF {snap.bnf_return_pct:+.3%})"
        if snap.banks_up >= min_against + 1:
            return True, f"bank_flip_up ({snap.banks_up}/8 banks)"

    return False, ""


def premium_bleed_exit(option_symbol: str) -> tuple[bool, str]:
    """Exit if held option premium drops sharply in lookback window."""
    drop = MICRO_EXIT.get("premium_drop_pct", 0.12)
    lookback = MICRO_EXIT["lookback_seconds"]
    ret = return_over_seconds(option_symbol, lookback)
    if ret is None:
        return False, ""
    if ret <= -drop:
        return True, f"premium_bleed ({option_symbol} {ret:.1%} in {lookback:.0f}s)"
    return False, ""


def theta_bleed_exit(option_symbol: str, entry_premium: float | None = None) -> tuple[bool, str]:
    """
    Soft risk exit: if premium has drifted down slowly (theta-like) beyond threshold
    without a bank flip — catches quiet bleed.
    """
    if not MICRO_EXIT.get("theta_bleed_enabled", True):
        return False, ""
    lookback = float(MICRO_EXIT.get("theta_lookback_seconds", 90))
    drop = float(MICRO_EXIT.get("theta_bleed_pct", 0.08))
    ret = return_over_seconds(option_symbol, lookback)
    if ret is None:
        return False, ""
    if ret <= -drop:
        return True, f"theta_bleed ({option_symbol} {ret:.1%} in {lookback:.0f}s)"
    return False, ""


def check_micro_exit(current_price: float) -> list[dict]:
    """
    Run micro exits. current_price should be option premium in option mode,
    or BNF LTP in fut mode.
    """
    if not MICRO_EXIT["enabled"] or not has_open_position():
        return []

    side = get_open_side()
    if not side:
        return []

    opt_sym = get_open_option_symbol()
    mode = get_open_mode()

    # 1) Option premium bleed (highest priority when streaming option)
    if mode == "option" and opt_sym:
        bleed, reason = premium_bleed_exit(opt_sym)
        if bleed:
            px = get_option_ltp(opt_sym) or current_price
            return force_close(px, f"micro_exit:{reason}")
        slow, reason = theta_bleed_exit(opt_sym)
        if slow:
            px = get_option_ltp(opt_sym) or current_price
            return force_close(px, f"micro_exit:{reason}")

    # 2) Bank flip against position
    snap = bank_tick_snapshot(MICRO_EXIT["lookback_seconds"])
    if snap is None:
        return []

    should_exit, reason = micro_exit_signal(side, snap)
    if not should_exit:
        return []

    px = current_price
    if mode == "option" and opt_sym:
        px = get_option_ltp(opt_sym) or current_price
    return force_close(px, f"micro_exit:{reason}")


def format_micro_status(snap: TickSnapshot, option_symbol: str | None = None) -> str:
    line = (
        f"  micro {snap.lookback_sec:.0f}s: banks up={snap.banks_up} "
        f"down={snap.banks_down} flat={snap.banks_flat} | BNF {snap.bnf_return_pct:+.3%}"
    )
    if option_symbol:
        ret = return_over_seconds(option_symbol, snap.lookback_sec)
        ltp = get_option_ltp(option_symbol)
        if ltp is not None:
            line += f" | {option_symbol} {ltp:.2f}"
        if ret is not None:
            line += f" ({ret:+.2%})"
    return line
