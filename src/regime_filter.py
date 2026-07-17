"""Multi-state regime filter: high_vol / trend / mean_revert."""

from __future__ import annotations

import pandas as pd

from config import REGIME, TRADING
from src.features import assign_regime_states, bank_agreement_score


def session_ok(df: pd.DataFrame) -> pd.Series:
    minutes = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index)
    open_min = 9 * 60 + 15 + REGIME["exclude_open_minutes"]
    close_min = 15 * 60 + 30 - REGIME["exclude_close_minutes"]
    return ((minutes >= open_min) & (minutes <= close_min)).fillna(False)


def apply_regime_filter(df: pd.DataFrame) -> pd.Series:
    """
    Tradable bars: session OK + regime in tradeable_states + bank agreement.
    """
    if "regime_state" not in df.columns:
        states = assign_regime_states(df)
    else:
        states = df["regime_state"]

    tradeable = set(REGIME.get("tradeable_states", ["trend", "mean_revert"]))
    mask = states.isin(tradeable) & session_ok(df)

    if "spread_pct" in df.columns:
        mask &= df["spread_pct"].fillna(0) <= REGIME.get("max_spread_pct", 0.0005)

    agreement = bank_agreement_score(df)
    mask &= agreement >= TRADING["min_bank_agreement"]

    # Fee-cover gate from GARCH expected move
    from config import OPTION_MODEL

    if OPTION_MODEL.get("require_vol_edge", True) and "vol_edge_ok" in df.columns:
        mask &= df["vol_edge_ok"].fillna(0).astype(bool)

    # Risk gate: skip high theta/IV-crush/shock entries
    if OPTION_MODEL.get("require_entry_risk_ok", True) and "entry_risk_ok" in df.columns:
        mask &= df["entry_risk_ok"].fillna(1).astype(bool)

    # Prefer Hurst aligned with regime when available
    if OPTION_MODEL.get("require_hurst_fit", False) and "hurst_regime_fit" in df.columns:
        mask &= df["hurst_regime_fit"].fillna(0) >= 0

    return mask.fillna(False)


def regime_state_series(df: pd.DataFrame) -> pd.Series:
    if "regime_state" in df.columns:
        return df["regime_state"]
    return assign_regime_states(df)
