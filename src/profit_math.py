"""
Profit + risk maths features:
  Black-76 IV/skew/greeks, GARCH vol, India VIX, PCR/OI,
  Hurst, AR residuals, entry-risk score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FORWARD_BARS, OPTION_MODEL, OPTION_SYMBOLS, TARGET_SYMBOL
from src.india_vix import load_india_vix, merge_vix_onto_panel
from src.options_math import (
    black76_delta,
    black76_gamma,
    black76_implied_vol,
    black76_theta,
    black76_vega,
)
from src.vol_models import add_vol_forecast_features


def col(symbol: str, field: str) -> str:
    return f"{symbol}__{field}"


def _years_to_expiry(index: pd.DatetimeIndex, days: float) -> np.ndarray:
    return np.full(len(index), max(days, 1.0) / 365.25, dtype=float)


def add_black76_features(df: pd.DataFrame) -> pd.DataFrame:
    """Implied vol + full greeks + skew from ATM CE/PE via Black-76."""
    empty = (
        "b76_ce_iv",
        "b76_pe_iv",
        "b76_atm_iv",
        "b76_skew",
        "b76_ce_delta",
        "b76_pe_delta",
        "b76_gamma",
        "b76_vega",
        "b76_theta_daily",
        "b76_straddle_iv",
        "b76_iv_chg_5m",
        "iv_minus_rv",
        "theta_risk",
        "gamma_risk",
        "vega_risk",
    )
    fut = col(TARGET_SYMBOL, "close")
    ce_c = col(OPTION_SYMBOLS[0], "close")
    pe_c = col(OPTION_SYMBOLS[1], "close")
    has_ce = ce_c in df.columns and df[ce_c].notna().any()
    has_pe = pe_c in df.columns and df[pe_c].notna().any()
    if fut not in df.columns or not (has_ce or has_pe):
        for c in empty:
            df[c] = np.nan
        return df

    T_days = float(OPTION_MODEL.get("atm_expiry_days", 14))
    T = _years_to_expiry(df.index, T_days)
    F = df[fut].to_numpy(dtype=float)
    step = float(OPTION_MODEL.get("strike_step", 100))
    K = np.round(F / step) * step

    ce_iv = np.full(len(df), np.nan)
    pe_iv = np.full(len(df), np.nan)
    ce_d = np.full(len(df), np.nan)
    pe_d = np.full(len(df), np.nan)
    gamma = np.full(len(df), np.nan)
    vega = np.full(len(df), np.nan)
    theta_d = np.full(len(df), np.nan)

    if has_ce:
        prem = df[ce_c].to_numpy(dtype=float)
        for i in range(len(df)):
            if not np.isfinite(prem[i]) or not np.isfinite(F[i]) or F[i] <= 0:
                continue
            ce_iv[i] = black76_implied_vol(prem[i], F[i], K[i], T[i], "CE")
            if np.isfinite(ce_iv[i]):
                ce_d[i] = black76_delta(F[i], K[i], T[i], ce_iv[i], "CE")
                gamma[i] = black76_gamma(F[i], K[i], T[i], ce_iv[i])
                vega[i] = black76_vega(F[i], K[i], T[i], ce_iv[i])
                th = black76_theta(F[i], K[i], T[i], ce_iv[i], "CE")
                theta_d[i] = th / 365.25 if np.isfinite(th) else np.nan
    if has_pe:
        prem = df[pe_c].to_numpy(dtype=float)
        for i in range(len(df)):
            if not np.isfinite(prem[i]) or not np.isfinite(F[i]) or F[i] <= 0:
                continue
            pe_iv[i] = black76_implied_vol(prem[i], F[i], K[i], T[i], "PE")
            if np.isfinite(pe_iv[i]):
                pe_d[i] = black76_delta(F[i], K[i], T[i], pe_iv[i], "PE")
                # Prefer PE greeks if CE missing
                if not np.isfinite(gamma[i]):
                    gamma[i] = black76_gamma(F[i], K[i], T[i], pe_iv[i])
                    vega[i] = black76_vega(F[i], K[i], T[i], pe_iv[i])
                    th = black76_theta(F[i], K[i], T[i], pe_iv[i], "PE")
                    theta_d[i] = th / 365.25 if np.isfinite(th) else np.nan

    atm_iv = np.nanmean(np.vstack([ce_iv, pe_iv]), axis=0)
    b76 = {
        "b76_ce_iv": ce_iv,
        "b76_pe_iv": pe_iv,
        "b76_ce_delta": ce_d,
        "b76_pe_delta": pe_d,
        "b76_gamma": gamma,
        "b76_vega": vega,
        "b76_theta_daily": theta_d,
        "b76_atm_iv": atm_iv,
        "b76_skew": pe_iv - ce_iv,
        "b76_straddle_iv": atm_iv,
        "b76_iv_chg_5m": pd.Series(atm_iv, index=df.index).diff(5),
    }
    if "forecast_vol" in df.columns:
        ann = df["forecast_vol"] * np.sqrt(375 * 252)
        b76["iv_minus_rv"] = atm_iv - ann
    else:
        b76["iv_minus_rv"] = np.nan

    prem_ref = None
    if has_ce:
        prem_ref = df[ce_c]
    elif has_pe:
        prem_ref = df[pe_c]
    theta_s = pd.Series(theta_d, index=df.index)
    gamma_s = pd.Series(gamma, index=df.index)
    vega_s = pd.Series(vega, index=df.index)
    if prem_ref is not None:
        b76["theta_risk"] = (
            (-theta_s).clip(lower=0) / prem_ref.replace(0, np.nan)
        ).clip(0, 5)
        b76["gamma_risk"] = (
            gamma_s.fillna(0) * F / prem_ref.replace(0, np.nan)
        ).clip(0, 10)
        b76["vega_risk"] = (
            vega_s.fillna(0) / prem_ref.replace(0, np.nan) / 100.0
        ).clip(0, 5)
    else:
        b76["theta_risk"] = np.nan
        b76["gamma_risk"] = np.nan
        b76["vega_risk"] = np.nan

    extra = pd.DataFrame(b76, index=df.index)
    overlap = [c for c in extra.columns if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    return pd.concat([base, extra], axis=1)


def enrich_pcr_oi(df: pd.DataFrame) -> pd.DataFrame:
    ce_oi = col(OPTION_SYMBOLS[0], "oi")
    pe_oi = col(OPTION_SYMBOLS[1], "oi")
    ce_vol = col(OPTION_SYMBOLS[0], "volume")
    pe_vol = col(OPTION_SYMBOLS[1], "volume")

    cols: dict = {}
    if ce_oi in df.columns and pe_oi in df.columns:
        ce_oi_n = pd.to_numeric(df[ce_oi], errors="coerce")
        pe_oi_n = pd.to_numeric(df[pe_oi], errors="coerce")
        oi_pcr = pe_oi_n / ce_oi_n.replace(0, np.nan)
        cols["oi_pcr"] = oi_pcr
        cols["oi_pcr_chg_5m"] = oi_pcr.diff(5)
        cols["oi_pcr_z"] = (
            (oi_pcr - oi_pcr.rolling(30, min_periods=10).mean())
            / oi_pcr.rolling(30, min_periods=10).std().replace(0, np.nan)
        )
        total_oi = ce_oi_n.fillna(0) + pe_oi_n.fillna(0)
        cols["oi_ce_share"] = ce_oi_n / total_oi.replace(0, np.nan)
        cols["oi_buildup"] = total_oi.diff(5)
    if ce_vol in df.columns and pe_vol in df.columns:
        ce_vol_n = pd.to_numeric(df[ce_vol], errors="coerce")
        pe_vol_n = pd.to_numeric(df[pe_vol], errors="coerce")
        pcr = pe_vol_n / ce_vol_n.replace(0, np.nan)
        cols["pcr"] = pcr
        cols["pcr_chg_5m"] = pcr.diff(5)
        cols["pcr_z"] = (
            (pcr - pcr.rolling(30, min_periods=10).mean())
            / pcr.rolling(30, min_periods=10).std().replace(0, np.nan)
        )
    if not cols:
        return df
    extra = pd.DataFrame(cols, index=df.index)
    overlap = [c for c in extra.columns if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    return pd.concat([base, extra], axis=1)


def add_profit_math_features(df: pd.DataFrame, refresh_vix: bool = False) -> pd.DataFrame:
    """Vol + VIX + PCR + Black-76 (before regime)."""
    fee = float(OPTION_MODEL.get("fee_edge_ret", 0.0008))
    df = add_vol_forecast_features(
        df, ret_col="ret_1m", fee_edge_ret=fee, forward_bars=FORWARD_BARS
    )
    try:
        vix = load_india_vix(refresh=refresh_vix)
        df = merge_vix_onto_panel(df, vix)
    except Exception as exc:
        print(f"  VIX merge skipped: {exc}")
        df["india_vix"] = np.nan
        df["india_vix_chg"] = np.nan
        df["india_vix_z"] = np.nan

    df = enrich_pcr_oi(df)
    if OPTION_MODEL.get("use_black76_features", True):
        df = add_black76_features(df)
    # Consolidate blocks after many column joins (quiet live-poll spam)
    return df.copy()


def add_post_regime_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hurst / AR / entry-risk after regime_state exists."""
    from src.risk_math import add_risk_math_features

    if OPTION_MODEL.get("use_risk_math", True):
        df = add_risk_math_features(df)
    return df
