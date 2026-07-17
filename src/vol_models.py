"""Volatility forecasting for fee-aware trade gates (EWMA + GARCH(1,1))."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ewma_variance(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics-style EWMA variance of returns."""
    r = returns.fillna(0.0).to_numpy(dtype=float)
    var = np.empty_like(r)
    var[0] = r[0] ** 2 if len(r) else 0.0
    for i in range(1, len(r)):
        var[i] = lam * var[i - 1] + (1.0 - lam) * r[i - 1] ** 2
    return pd.Series(var, index=returns.index)


def garch11_variance(
    returns: pd.Series,
    omega: float = 1e-8,
    alpha: float = 0.08,
    beta: float = 0.90,
) -> pd.Series:
    """
    Simple causal GARCH(1,1) variance path (no MLE — stable defaults for 1-min).
    sigma2_t = omega + alpha * r_{t-1}^2 + beta * sigma2_{t-1}
    """
    r = returns.fillna(0.0).to_numpy(dtype=float)
    var = np.empty_like(r)
    # seed with sample var of first window
    seed = float(np.nanvar(r[: min(50, len(r))])) if len(r) else omega
    var[0] = max(seed, omega)
    for i in range(1, len(r)):
        var[i] = omega + alpha * (r[i - 1] ** 2) + beta * var[i - 1]
        if not np.isfinite(var[i]) or var[i] <= 0:
            var[i] = omega
    return pd.Series(var, index=returns.index)


def gjr_garch_variance(
    returns: pd.Series,
    omega: float = 1e-8,
    alpha: float = 0.05,
    gamma: float = 0.08,
    beta: float = 0.88,
) -> pd.Series:
    """GJR-GARCH: extra weight on negative returns (leverage effect)."""
    r = returns.fillna(0.0).to_numpy(dtype=float)
    var = np.empty_like(r)
    seed = float(np.nanvar(r[: min(50, len(r))])) if len(r) else omega
    var[0] = max(seed, omega)
    for i in range(1, len(r)):
        neg = 1.0 if r[i - 1] < 0 else 0.0
        var[i] = (
            omega
            + (alpha + gamma * neg) * (r[i - 1] ** 2)
            + beta * var[i - 1]
        )
        if not np.isfinite(var[i]) or var[i] <= 0:
            var[i] = omega
    return pd.Series(var, index=returns.index)


def add_vol_forecast_features(
    df: pd.DataFrame,
    ret_col: str = "ret_1m",
    fee_edge_ret: float = 0.0008,
    forward_bars: int = 2,
) -> pd.DataFrame:
    """
    Attach vol forecasts and a fee-cover score:
      expected |move| over forward_bars vs fee_edge_ret.
    """
    if ret_col not in df.columns:
        df["ewma_vol"] = np.nan
        df["garch_vol"] = np.nan
        df["gjr_vol"] = np.nan
        df["vol_edge_ratio"] = np.nan
        df["vol_edge_ok"] = 0
        return df

    r = df[ret_col]
    ewma_var = ewma_variance(r)
    garch_var = garch11_variance(r)
    gjr_var = gjr_garch_variance(r)

    df["ewma_vol"] = np.sqrt(ewma_var)
    df["garch_vol"] = np.sqrt(garch_var)
    df["gjr_vol"] = np.sqrt(gjr_var)
    # Blend: GJR reacts to selloffs; GARCH smoother
    df["forecast_vol"] = 0.5 * df["garch_vol"] + 0.5 * df["gjr_vol"]
    # Expected move over FORWARD_BARS (sqrt-time)
    df["expected_move"] = df["forecast_vol"] * np.sqrt(float(forward_bars))
    df["vol_edge_ratio"] = df["expected_move"] / max(fee_edge_ret, 1e-8)
    # Gate: expected move should clear fee barrier (ratio >= 1)
    df["vol_edge_ok"] = (df["vol_edge_ratio"] >= 1.0).astype(int)
    df["vol_spike"] = (
        df["forecast_vol"] > df["forecast_vol"].rolling(60, min_periods=20).median() * 1.6
    ).astype(int)
    return df
