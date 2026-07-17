"""Optional Numba kernels for ring-buffer return / EWMA (fallback to numpy)."""

from __future__ import annotations

import numpy as np

_NUMBA_OK = False
try:
    from numba import njit

    _NUMBA_OK = True

    @njit(cache=True)
    def _ewma_numba(px: np.ndarray, alpha: float) -> float:
        e = px[0]
        for i in range(1, px.shape[0]):
            e = alpha * px[i] + (1.0 - alpha) * e
        return float(e)

    @njit(cache=True)
    def _return_over_numba(ts: np.ndarray, px: np.ndarray, t_end: float, horizon: float) -> float:
        t_start = t_end - horizon
        p0 = -1.0
        for i in range(ts.shape[0]):
            if ts[i] <= t_start:
                p0 = px[i]
        if p0 <= 0.0:
            return np.nan
        p1 = px[ts.shape[0] - 1]
        return (p1 / p0) - 1.0

except Exception:  # noqa: BLE001
    _NUMBA_OK = False


def numba_available() -> bool:
    return _NUMBA_OK


def ewma_fast(px: np.ndarray, span: int) -> float:
    alpha = 2.0 / (span + 1.0)
    if _NUMBA_OK and px.size > 8:
        return float(_ewma_numba(px.astype(np.float64), alpha))
    e = float(px[0])
    for x in px[1:]:
        e = alpha * float(x) + (1.0 - alpha) * e
    return e


def return_over_fast(ts: np.ndarray, px: np.ndarray, t_end: float, horizon: float) -> float | None:
    if _NUMBA_OK and ts.size > 8:
        r = float(_return_over_numba(ts.astype(np.float64), px.astype(np.float64), t_end, horizon))
        return None if np.isnan(r) else r
    t_start = t_end - horizon
    idxs = np.where(ts <= t_start)[0]
    if len(idxs) == 0:
        return None
    p0 = float(px[idxs[-1]])
    p1 = float(px[-1])
    if p0 <= 0:
        return None
    return (p1 / p0) - 1.0
