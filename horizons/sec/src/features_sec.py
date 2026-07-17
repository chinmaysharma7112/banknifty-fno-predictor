"""Per-horizon features from ring buffers (EWMA + z-score + optional NIFTY relative)."""

from __future__ import annotations

from dataclasses import dataclass

from config import (
    EWMA_PRICE_SPAN,
    HORIZONS_SEC,
    NIFTY50_BUFFER,
    TARGET_FUT,
    USE_EWMA_RETURNS,
    USE_ZSCORE_RETURNS,
    ZSCORE_LOOKBACK_SEC,
)
from src.bars import MarketBuffers
from src.breadth import BreadthResult, bank_breadth


@dataclass
class HorizonFeature:
    horizon_sec: int
    fut_ret: float | None
    z_ret: float | None
    breadth: BreadthResult
    ewma_px: float | None
    nifty_ret: float | None = None
    relative_ret: float | None = None  # fut_ret - nifty_ret


def compute_horizon_features(buffers: MarketBuffers) -> dict[int, HorizonFeature]:
    out: dict[int, HorizonFeature] = {}
    buf = buffers.get(TARGET_FUT)
    nifty = buffers.get(NIFTY50_BUFFER)
    ewma = buf.ewma_price(span=EWMA_PRICE_SPAN)
    for h in HORIZONS_SEC:
        ret = buf.return_over(float(h), use_ewma=USE_EWMA_RETURNS)
        z = None
        if USE_ZSCORE_RETURNS:
            z = buf.zscore_return(
                float(h),
                float(ZSCORE_LOOKBACK_SEC),
                use_ewma=USE_EWMA_RETURNS,
            )
        nret = nifty.return_over(float(h), use_ewma=USE_EWMA_RETURNS) if nifty.size() > 1 else None
        rel = None
        if ret is not None and nret is not None:
            rel = ret - nret
        br = bank_breadth(buffers, float(h))
        out[h] = HorizonFeature(
            horizon_sec=h,
            fut_ret=ret,
            z_ret=z,
            breadth=br,
            ewma_px=ewma,
            nifty_ret=nret,
            relative_ret=rel,
        )
    return out
