"""Minimal metrics helpers for the daily walk-forward harness."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe_from_daily(daily_pnl: pd.Series, ann_factor: float = 252.0) -> float:
    """Daily PnL Sharpe (mean/std * sqrt(ann_factor)). NaN if <2 days or zero vol."""
    s = daily_pnl.dropna()
    if len(s) < 2:
        return float("nan")
    std = float(s.std(ddof=1))
    if std <= 1e-12:
        return float("nan")
    return float(s.mean() / std * np.sqrt(ann_factor))
