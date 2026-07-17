"""14-bank free-float breadth."""

from __future__ import annotations

from dataclasses import dataclass

from config import BANK_NSE_SYMBOLS, BANK_WEIGHTS, BREADTH_RET_THRESHOLD
from src.bars import MarketBuffers


@dataclass
class BreadthResult:
    score: float  # weighted signed agreement in [-1, 1]
    n_up: int
    n_down: int
    n_flat: int
    direction: str  # BUY / SELL / FLAT


def bank_breadth(buffers: MarketBuffers, horizon_sec: float) -> BreadthResult:
    """Weighted bank agreement over horizon."""
    score = 0.0
    w_sum = 0.0
    n_up = n_down = n_flat = 0
    for sym in BANK_NSE_SYMBOLS:
        ret = buffers.get(sym).return_over(horizon_sec)
        w = BANK_WEIGHTS.get(sym, 0.01)
        if ret is None:
            n_flat += 1
            continue
        w_sum += w
        if ret > BREADTH_RET_THRESHOLD:
            score += w
            n_up += 1
        elif ret < -BREADTH_RET_THRESHOLD:
            score -= w
            n_down += 1
        else:
            n_flat += 1
    if w_sum > 0:
        score /= w_sum
    if score > 0.15:
        direction = "BUY"
    elif score < -0.15:
        direction = "SELL"
    else:
        direction = "FLAT"
    return BreadthResult(score=score, n_up=n_up, n_down=n_down, n_flat=n_flat, direction=direction)
