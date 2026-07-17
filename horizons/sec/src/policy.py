"""Sticky HOLD / stop / exit policy + risk gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from config import (
    CHARGE_TP_MULT,
    COOLDOWN_AFTER_EXIT_SEC,
    COOLDOWN_AFTER_LOSS_SEC,
    COOLDOWN_AFTER_STOP_SEC,
    CUSUM_GATE_ENABLED,
    DAILY_LOSS_BREAKER_PCT,
    DAILY_PROFIT_TARGET,
    ENTRY_END_HHMM,
    ENTRY_HORIZONS_SEC,
    ENTRY_START_HHMM,
    MAX_CONSECUTIVE_LOSSES,
    MAX_POSITIONS,
    MAX_SPREAD_PCT,
    MAX_TRADES_PER_DAY,
    MIN_BREADTH_SCORE,
    MIN_CONFIDENCE_FOR_ENTRY,
    MIN_ENTRY_CONSENSUS,
    MIN_HOLD_SEC,
    MIN_OI,
    OTM_STOP_PREMIUM_THRESH,
    REQUIRE_SHORT_ALIGN,
    SHORT_HORIZON_SEC,
    STARTING_CAPITAL,
    STICKY_HORIZONS_SEC,
    STOP_LOSS_PCT,
    STOP_LOSS_PCT_OTM,
    TAKE_PROFIT_PCT,
    UNIFIED_EXIT_ON_FLIP,
    USE_UNIFIED_CONTEXT,
    VIX_GATE_ENABLED,
    VIX_MAX_FOR_ENTRY,
)
from src.charges import estimate_round_trip_at_entry, round_trip_charges
from src.cusum import CusumDetector
from src.signals_sec import HorizonVote, compute_confidence, count_direction, longer_consensus

try:
    from shared.unified_context import UnifiedSnapshot
except ImportError:
    UnifiedSnapshot = None  # type: ignore[misc, assignment]

IST = ZoneInfo("Asia/Kolkata")


@dataclass
class RiskState:
    capital: float = STARTING_CAPITAL
    day: str = ""
    day_pnl: float = 0.0
    trades_today: int = 0
    cooldown_until: float = 0.0
    halted: bool = False
    consecutive_losses: int = 0


@dataclass
class Position:
    side: str  # CE or PE (long premium)
    option_key: str
    entry_premium: float
    entry_ts: float
    qty: int  # lots * lot_size
    lots: int = 1


@dataclass
class PolicyDecision:
    action: str  # ENTER_CE / ENTER_PE / HOLD / EXIT / FLAT / BLOCKED
    reason: str
    longer: str
    short_vote: str
    unrealized_pct: float | None = None


def _tod_ok(now: datetime | None = None) -> bool:
    now = now or datetime.now(IST)
    t = (now.hour, now.minute)
    return ENTRY_START_HHMM <= t <= ENTRY_END_HHMM


def _reset_day(risk: RiskState, now: datetime | None = None) -> None:
    now = now or datetime.now(IST)
    d = now.strftime("%Y-%m-%d")
    if risk.day != d:
        risk.day = d
        risk.day_pnl = 0.0
        risk.trades_today = 0
        risk.halted = False


def liquidity_ok(quote: dict | None) -> tuple[bool, str]:
    if not quote:
        return False, "no_quote"
    ltp = float(quote.get("ltp") or 0)
    bid = float(quote.get("bid") or 0)
    ask = float(quote.get("ask") or 0)
    oi = float(quote.get("oi") or 0)
    if ltp <= 0:
        return False, "no_ltp"
    mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else ltp
    if mid <= 0:
        return False, "bad_mid"
    spread = abs(ask - bid) / mid if bid > 0 and ask > 0 else 0.0
    if spread > MAX_SPREAD_PCT:
        return False, f"spread={spread:.3f}"
    if oi < MIN_OI:
        return False, f"oi={oi:.0f}"
    return True, "ok"


def size_lots(capital: float, entry_premium: float, lot_size: int) -> int:
    """
    Lots by stop-risk budget; if that yields 0 but cash covers 1-lot debit + buffer,
    allow 1 lot (needed at Rs5k when ATM premium is large vs 1% risk budget).
    """
    from config import RISK_PER_TRADE_PCT

    if entry_premium <= 0 or lot_size <= 0:
        return 0
    risk_budget = capital * RISK_PER_TRADE_PCT
    risk_per_lot = entry_premium * STOP_LOSS_PCT * lot_size
    lots = int(risk_budget // risk_per_lot) if risk_per_lot > 0 else 0
    lots = max(0, min(lots, 5))
    if lots >= 1:
        return lots
    # Fallback: 1 lot if premium debit + est. RT charges + Rs50 buffer fits
    turn = entry_premium * lot_size
    try:
        chg = estimate_round_trip_at_entry(turn)
    except Exception:
        chg = 50.0
    if turn + chg + 50 <= capital:
        return 1
    return 0


def _stop_loss_pct(entry_premium: float) -> float:
    if entry_premium > 0 and entry_premium < OTM_STOP_PREMIUM_THRESH:
        return STOP_LOSS_PCT_OTM
    return STOP_LOSS_PCT


def _unified_blocks_entry(direction: str, snap: object | None) -> tuple[bool, str]:
    if not USE_UNIFIED_CONTEXT:
        return False, ""
    if snap is None or UnifiedSnapshot is None:
        return True, "no_unified"
    ok, why = snap.allows(direction)  # type: ignore[union-attr]
    return not ok, why


def _breadth_ok(votes: dict[int, HorizonVote], direction: str) -> bool:
    """Weighted bank basket must lean the same way as entry."""
    for h in ENTRY_HORIZONS_SEC:
        v = votes.get(h)
        if not v or v.vote != direction:
            continue
        if v.breadth_score >= MIN_BREADTH_SCORE:
            return True
        if v.breadth_score <= -MIN_BREADTH_SCORE and direction == "SELL":
            return True
    return False


def _entry_gates(
    direction: str,
    votes: dict[int, HorizonVote],
    short_vote: str,
    risk: RiskState,
    now_ts: float,
    unified_snap: object | None = None,
) -> PolicyDecision | None:
    """Return BLOCKED decision if any quality gate fails, else None."""
    if risk.consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
        return PolicyDecision("BLOCKED", f"loss_streak={risk.consecutive_losses}", direction, short_vote)

    conf = compute_confidence(votes, direction)
    if conf < MIN_CONFIDENCE_FOR_ENTRY:
        return PolicyDecision("BLOCKED", f"conf={conf:.0f}<{MIN_CONFIDENCE_FOR_ENTRY:.0f}", direction, short_vote)

    if REQUIRE_SHORT_ALIGN:
        oppose = "SELL" if direction == "BUY" else "BUY"
        if short_vote == oppose:
            return PolicyDecision("BLOCKED", "short_opposes", direction, short_vote)

    if not _breadth_ok(votes, direction):
        return PolicyDecision("BLOCKED", "weak_banks", direction, short_vote)

    blocked, why = _unified_blocks_entry(direction, unified_snap)
    if blocked:
        return PolicyDecision("BLOCKED", f"unified:{why}", direction, short_vote)

    return None


def _sticky_support(votes: dict[int, HorizonVote]) -> str:
    """5s+ consensus for HOLD/dip (plan: 2s vs 5s+). Entry still uses 10s+."""
    return longer_consensus(votes, STICKY_HORIZONS_SEC)


def _charge_aware_tp(position: Position, exit_px: float) -> bool:
    """True when unrealized gross covers CHARGE_TP_MULT × estimated round-trip charges."""
    if exit_px <= 0 or position.entry_premium <= 0 or position.qty <= 0:
        return False
    buy_to = position.entry_premium * position.qty
    sell_to = exit_px * position.qty
    gross = sell_to - buy_to
    if gross <= 0:
        return False
    try:
        need = CHARGE_TP_MULT * round_trip_charges(buy_to, sell_to).total
    except Exception:
        need = CHARGE_TP_MULT * estimate_round_trip_at_entry(buy_to)
    return gross >= need


def decide(
    votes: dict[int, HorizonVote],
    position: Position | None,
    risk: RiskState,
    option_quotes: dict[str, dict],
    now_ts: float,
    lot_size: int = 15,
    dry_run: bool = False,
    vix: float | None = None,
    cusum: CusumDetector | None = None,
    ignore_tod: bool = False,
    ignore_breaker: bool = False,
    unified_snap: object | None = None,
) -> PolicyDecision:
    _reset_day(risk)
    longer = longer_consensus(votes, ENTRY_HORIZONS_SEC)
    sticky = _sticky_support(votes)
    n_buy = count_direction(votes, ENTRY_HORIZONS_SEC, "BUY")
    n_sell = count_direction(votes, ENTRY_HORIZONS_SEC, "SELL")
    short = votes.get(SHORT_HORIZON_SEC)
    short_vote = short.vote if short else "FLAT"

    # --- manage open position ---
    if position is not None:
        q = option_quotes.get(position.option_key) or {}
        # mark with bid for exit realism when available
        px = float(q.get("bid") or q.get("ltp") or position.entry_premium)
        unreal = (px / position.entry_premium) - 1.0 if position.entry_premium > 0 else 0.0
        held = now_ts - position.entry_ts
        sl_pct = _stop_loss_pct(position.entry_premium)

        if unreal <= -sl_pct:
            risk.cooldown_until = max(risk.cooldown_until, now_ts + COOLDOWN_AFTER_STOP_SEC)
            return PolicyDecision("EXIT", "stop_loss", longer, short_vote, unreal)

        pos_dir = "BUY" if position.side == "CE" else "SELL"
        if UNIFIED_EXIT_ON_FLIP and unified_snap is not None and held >= 30:
            if position.side == "CE" and getattr(unified_snap, "aligned_down", False):
                risk.cooldown_until = max(risk.cooldown_until, now_ts + COOLDOWN_AFTER_EXIT_SEC)
                return PolicyDecision("EXIT", "unified_flip", longer, short_vote, unreal)
            if position.side == "PE" and getattr(unified_snap, "aligned_up", False):
                risk.cooldown_until = max(risk.cooldown_until, now_ts + COOLDOWN_AFTER_EXIT_SEC)
                return PolicyDecision("EXIT", "unified_flip", longer, short_vote, unreal)

        # Charge-aware take-profit (preferred over bare % when both fire)
        if _charge_aware_tp(position, px):
            risk.cooldown_until = max(risk.cooldown_until, now_ts + COOLDOWN_AFTER_EXIT_SEC)
            return PolicyDecision("EXIT", "take_profit_charges", longer, short_vote, unreal)

        if unreal >= TAKE_PROFIT_PCT and _charge_aware_tp(position, px):
            risk.cooldown_until = max(risk.cooldown_until, now_ts + COOLDOWN_AFTER_EXIT_SEC)
            return PolicyDecision("EXIT", "take_profit", longer, short_vote, unreal)

        # sticky: 2s conflicts with 5s+ that still supports position → HOLD
        if short_vote != "FLAT" and short_vote != pos_dir and sticky == pos_dir:
            return PolicyDecision("HOLD", "short_vs_5s_plus_sticky", longer, short_vote, unreal)

        # entry-horizon (10s+) flipped against position — only after min hold
        if longer != "FLAT" and longer != pos_dir:
            if held < MIN_HOLD_SEC:
                return PolicyDecision("HOLD", "min_hold", longer, short_vote, unreal)
            risk.cooldown_until = max(risk.cooldown_until, now_ts + COOLDOWN_AFTER_EXIT_SEC)
            return PolicyDecision("EXIT", "longer_flip", longer, short_vote, unreal)

        # underwater but 5s+ still with us → HOLD (dip)
        if unreal < 0 and sticky == pos_dir:
            return PolicyDecision("HOLD", "dip_hold", longer, short_vote, unreal)

        return PolicyDecision("HOLD", "in_position", longer, short_vote, unreal)

    # --- flat: consider entry ---
    if not ignore_breaker:
        if risk.halted or risk.day_pnl <= -DAILY_LOSS_BREAKER_PCT * risk.capital:
            risk.halted = True
            return PolicyDecision("BLOCKED", "daily_breaker", longer, short_vote)
    else:
        risk.halted = False

    if now_ts < risk.cooldown_until:
        return PolicyDecision("BLOCKED", "cooldown", longer, short_vote)

    if risk.trades_today >= MAX_TRADES_PER_DAY:
        return PolicyDecision("BLOCKED", "max_trades", longer, short_vote)

    if DAILY_PROFIT_TARGET > 0 and risk.day_pnl >= DAILY_PROFIT_TARGET:
        return PolicyDecision("BLOCKED", f"profit_target={risk.day_pnl:.0f}", longer, short_vote)

    if not ignore_tod and not dry_run and not _tod_ok():
        return PolicyDecision("BLOCKED", "tod", longer, short_vote)

    if VIX_GATE_ENABLED and vix is not None and vix > VIX_MAX_FOR_ENTRY:
        return PolicyDecision("BLOCKED", f"vix={vix:.1f}", longer, short_vote)

    if CUSUM_GATE_ENABLED and cusum is not None and longer in ("BUY", "SELL"):
        if not cusum.allows(longer):
            return PolicyDecision("BLOCKED", f"cusum={cusum.last_side}", longer, short_vote)

    if MAX_POSITIONS < 1:
        return PolicyDecision("FLAT", "max_positions", longer, short_vote)

    if longer == "BUY" and n_buy >= MIN_ENTRY_CONSENSUS:
        blocked = _entry_gates("BUY", votes, short_vote, risk, now_ts, unified_snap)
        if blocked:
            return blocked
        ok, why = liquidity_ok(option_quotes.get("CE_0"))
        if not ok:
            return PolicyDecision("BLOCKED", f"liq_CE:{why}", longer, short_vote)
        return PolicyDecision("ENTER_CE", "longer_buy", longer, short_vote)
    if longer == "SELL" and n_sell >= MIN_ENTRY_CONSENSUS:
        blocked = _entry_gates("SELL", votes, short_vote, risk, now_ts, unified_snap)
        if blocked:
            return blocked
        ok, why = liquidity_ok(option_quotes.get("PE_0"))
        if not ok:
            return PolicyDecision("BLOCKED", f"liq_PE:{why}", longer, short_vote)
        return PolicyDecision("ENTER_PE", "longer_sell", longer, short_vote)

    return PolicyDecision("FLAT", "no_consensus", longer, short_vote)
