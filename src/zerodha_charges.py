"""Zerodha-style charges for Bank Nifty option buy/sell (post Apr 2026 STT)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChargeBreakdown:
    brokerage: float
    stt: float
    exchange: float
    sebi: float
    stamp: float
    gst: float
    total: float


def option_leg_charges(premium_turnover: float, side: str) -> ChargeBreakdown:
    """
    Charges for one executed options order.
    premium_turnover = premium_per_unit * quantity (lot_size).
    side: 'BUY' or 'SELL'
    """
    brokerage = 20.0
    exchange = premium_turnover * 0.0003553  # NSE ~0.03553%
    sebi = premium_turnover * (10.0 / 1e7)  # Rs 10 / crore
    stamp = premium_turnover * 0.00003 if side.upper() == "BUY" else 0.0
    stt = premium_turnover * 0.0015 if side.upper() == "SELL" else 0.0  # 0.15% sell
    gst = 0.18 * (brokerage + exchange + sebi)
    total = brokerage + stt + exchange + sebi + stamp + gst
    return ChargeBreakdown(
        brokerage=brokerage,
        stt=stt,
        exchange=exchange,
        sebi=sebi,
        stamp=stamp,
        gst=gst,
        total=total,
    )


def round_trip_charges(buy_turnover: float, sell_turnover: float) -> ChargeBreakdown:
    b = option_leg_charges(buy_turnover, "BUY")
    s = option_leg_charges(sell_turnover, "SELL")
    return ChargeBreakdown(
        brokerage=b.brokerage + s.brokerage,
        stt=b.stt + s.stt,
        exchange=b.exchange + s.exchange,
        sebi=b.sebi + s.sebi,
        stamp=b.stamp + s.stamp,
        gst=b.gst + s.gst,
        total=b.total + s.total,
    )


def estimate_round_trip_at_entry(entry_turnover: float) -> float:
    """Conservative estimate assuming exit at same premium."""
    return round_trip_charges(entry_turnover, entry_turnover).total
