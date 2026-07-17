"""Black-76 pricing / implied vol / delta for Bank Nifty futures options."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(F: float, K: float, T: float, sigma: float) -> tuple[float, float]:
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return np.nan, np.nan
    vol_sqrt = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt
    d2 = d1 - vol_sqrt
    return d1, d2


def black76_price(F: float, K: float, T: float, sigma: float, opt: str = "CE") -> float:
    """Undiscounted Black-76 premium (futures options)."""
    d1, d2 = _d1_d2(F, K, T, sigma)
    if np.isnan(d1):
        return np.nan
    if opt.upper() in ("CE", "C", "CALL"):
        return float(F * norm.cdf(d1) - K * norm.cdf(d2))
    return float(K * norm.cdf(-d2) - F * norm.cdf(-d1))


def black76_delta(F: float, K: float, T: float, sigma: float, opt: str = "CE") -> float:
    d1, _ = _d1_d2(F, K, T, sigma)
    if np.isnan(d1):
        return np.nan
    if opt.upper() in ("CE", "C", "CALL"):
        return float(norm.cdf(d1))
    return float(norm.cdf(d1) - 1.0)


def black76_vega(F: float, K: float, T: float, sigma: float) -> float:
    d1, _ = _d1_d2(F, K, T, sigma)
    if np.isnan(d1) or T <= 0:
        return np.nan
    return float(F * norm.pdf(d1) * np.sqrt(T))


def black76_gamma(F: float, K: float, T: float, sigma: float) -> float:
    d1, _ = _d1_d2(F, K, T, sigma)
    if np.isnan(d1) or T <= 0 or sigma <= 0 or F <= 0:
        return np.nan
    return float(norm.pdf(d1) / (F * sigma * np.sqrt(T)))


def black76_theta(F: float, K: float, T: float, sigma: float, opt: str = "CE") -> float:
    """Calendar theta (per year); divide by 365 for daily approx."""
    d1, d2 = _d1_d2(F, K, T, sigma)
    if np.isnan(d1) or T <= 0 or sigma <= 0:
        return np.nan
    # Futures options (r≈0): theta ≈ -F n(d1) sigma / (2 sqrt(T))
    base = -F * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
    return float(base)


def black76_greeks(
    F: float, K: float, T: float, sigma: float, opt: str = "CE"
) -> dict[str, float]:
    return {
        "delta": black76_delta(F, K, T, sigma, opt),
        "gamma": black76_gamma(F, K, T, sigma),
        "vega": black76_vega(F, K, T, sigma),
        "theta": black76_theta(F, K, T, sigma, opt),
    }


def black76_implied_vol(
    premium: float,
    F: float,
    K: float,
    T: float,
    opt: str = "CE",
    lo: float = 1e-4,
    hi: float = 5.0,
    tol: float = 1e-6,
    max_iter: int = 60,
) -> float:
    """Newton / bisection hybrid for Black-76 IV."""
    if (
        premium is None
        or np.isnan(premium)
        or premium <= 0
        or F <= 0
        or K <= 0
        or T <= 0
    ):
        return np.nan
    # Intrinsic floor
    if opt.upper() in ("CE", "C", "CALL"):
        intrinsic = max(F - K, 0.0)
    else:
        intrinsic = max(K - F, 0.0)
    if premium < intrinsic * 0.99:
        return np.nan

    sigma = 0.25
    for _ in range(max_iter):
        price = black76_price(F, K, T, sigma, opt)
        vega = black76_vega(F, K, T, sigma)
        if np.isnan(price) or np.isnan(vega) or vega < 1e-12:
            break
        diff = price - premium
        if abs(diff) < tol:
            return float(np.clip(sigma, lo, hi))
        sigma = float(np.clip(sigma - diff / vega, lo, hi))

    # Bisection fallback
    a, b = lo, hi
    for _ in range(80):
        mid = 0.5 * (a + b)
        pm = black76_price(F, K, T, mid, opt)
        if np.isnan(pm):
            return np.nan
        if abs(pm - premium) < tol:
            return mid
        if pm > premium:
            b = mid
        else:
            a = mid
    return float(0.5 * (a + b))


def implied_vol_series(
    premiums: np.ndarray,
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    opt: str,
) -> np.ndarray:
    """Row-wise IV; slow but only used when ATM option columns exist."""
    out = np.full(len(premiums), np.nan, dtype=float)
    for i in range(len(premiums)):
        out[i] = black76_implied_vol(
            float(premiums[i]),
            float(F[i]),
            float(K[i]),
            float(T[i]),
            opt=opt,
        )
    return out
