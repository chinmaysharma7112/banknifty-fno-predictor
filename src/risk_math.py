"""
Risk / predictability maths:
  Hurst exponent, AR residuals, greek risk scores, IV-crush risk.
Helps cut bad trades even when direction model is unsure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _join_cols(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """Assign many columns in one block to avoid fragmented-frame warnings."""
    if not cols:
        return df
    extra = pd.DataFrame(cols, index=df.index)
    overlap = [c for c in extra.columns if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    return pd.concat([base, extra], axis=1)


def rolling_hurst(returns: pd.Series, window: int = 64) -> pd.Series:
    """
    Simplified Hurst via rescaled range on rolling windows.
    H~0.5 random walk; H>0.55 persistent trend; H<0.45 mean-revert.
    """
    r = returns.fillna(0.0).to_numpy(dtype=float)
    out = np.full(len(r), np.nan)
    for i in range(window, len(r)):
        x = r[i - window : i]
        if np.allclose(x, 0):
            out[i] = 0.5
            continue
        mean = x.mean()
        y = np.cumsum(x - mean)
        r_s = (y.max() - y.min()) / (x.std() + 1e-12)
        if r_s <= 0:
            out[i] = 0.5
            continue
        # H ≈ log(R/S) / log(n)
        out[i] = float(np.clip(np.log(r_s) / np.log(window), 0.05, 0.95))
    return pd.Series(out, index=returns.index)


def ar_residual_features(df: pd.DataFrame, ret_col: str = "ret_1m") -> pd.DataFrame:
    """
    AR(1)/AR(2) style residuals: unexpected move vs short memory.
    Large |resid| = shock (risk↑); small resid in trend = cleaner signal.
    """
    if ret_col not in df.columns:
        return _join_cols(
            df,
            {
                "ar1_pred": np.nan,
                "ar1_resid": np.nan,
                "ar2_resid": np.nan,
                "ar_shock": 0,
                "ar_signal_clean": 0,
            },
        )

    r = df[ret_col]
    lag1 = r.shift(1)
    lag2 = r.shift(2)
    win = 30
    cov = r.rolling(win, min_periods=10).cov(lag1)
    var = lag1.rolling(win, min_periods=10).var()
    phi = (cov / var.replace(0, np.nan)).clip(-0.99, 0.99)
    pred1 = phi * lag1
    resid1 = r - pred1

    cov2 = r.rolling(win, min_periods=10).cov(lag2)
    var2 = lag2.rolling(win, min_periods=10).var()
    a2 = (0.5 * cov2 / var2.replace(0, np.nan)).clip(-0.5, 0.5)
    a1 = (phi * 0.7).clip(-0.9, 0.9)
    pred2 = a1 * lag1 + a2 * lag2
    resid2 = r - pred2

    rs = resid1.rolling(30, min_periods=10).std()
    return _join_cols(
        df,
        {
            "ar1_pred": pred1,
            "ar1_resid": resid1,
            "ar2_resid": resid2,
            "ar_shock": (resid1.abs() > 2.0 * rs).astype(int),
            "ar_signal_clean": ((resid1.abs() <= 1.0 * rs) & (r.abs() > 0)).astype(int),
        },
    )


def add_risk_math_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hurst + AR residuals + composite risk score."""
    if "ret_1m" in df.columns:
        hurst = rolling_hurst(df["ret_1m"], window=64)
        df = _join_cols(
            df,
            {
                "hurst_64": hurst,
                "hurst_persist": (hurst >= 0.55).astype(int),
                "hurst_revert": (hurst <= 0.45).astype(int),
            },
        )
    else:
        df = _join_cols(
            df,
            {"hurst_64": np.nan, "hurst_persist": 0, "hurst_revert": 0},
        )

    df = ar_residual_features(df)

    if "regime_state" in df.columns:
        hurst_fit = np.where(
            df["regime_state"] == "trend",
            (df["hurst_64"] - 0.5).clip(-0.5, 0.5),
            np.where(
                df["regime_state"] == "mean_revert",
                (0.5 - df["hurst_64"]).clip(-0.5, 0.5),
                0.0,
            ),
        )
    else:
        hurst_fit = 0.0

    risk = pd.Series(0.0, index=df.index)
    if "vol_spike" in df.columns:
        risk = risk + df["vol_spike"].fillna(0) * 1.0
    if "ar_shock" in df.columns:
        risk = risk + df["ar_shock"].fillna(0) * 1.0
    if "india_vix_z" in df.columns:
        risk = risk + (df["india_vix_z"].fillna(0).clip(lower=0) / 2.0)
    if "iv_minus_rv" in df.columns:
        risk = risk + (df["iv_minus_rv"].fillna(0).clip(lower=0) * 2.0)
    if "b76_theta_daily" in df.columns:
        risk = risk + df.get("theta_risk", pd.Series(0, index=df.index)).fillna(0)

    return _join_cols(
        df,
        {
            "hurst_regime_fit": hurst_fit,
            "entry_risk_score": risk,
            "entry_risk_ok": (risk <= 1.5).astype(int),
        },
    )
