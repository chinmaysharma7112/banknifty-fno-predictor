"""Walk-forward validation helpers: lookahead audit, naive baseline, Sharpe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FORWARD_BARS


# Columns that intentionally look ahead (labels / evaluation only).
_LOOKAHEAD_OK_PREFIXES = ("label_", "fwd_")
_LOOKAHEAD_OK_EXACT = {"fwd_close", "fwd_ce", "fwd_pe", "fwd_ret"}


def audit_lookahead(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """
    Sanity-check that model features are lag-only.

    Heuristic: any column whose name starts with label_/fwd_ must not be in
    feature_cols. Also flag columns that are exact copies of a future shift
    of close (correlation ~1 with shift(-k) for k>0) — rare but catches bugs.
    """
    leaked = [
        c
        for c in feature_cols
        if any(c.startswith(p) for p in _LOOKAHEAD_OK_PREFIXES) or c in _LOOKAHEAD_OK_EXACT
    ]
    suspicious: list[str] = []
    close_candidates = [c for c in df.columns if c.endswith("__close")]
    if close_candidates and len(df) > 50:
        ref = df[close_candidates[0]].astype(float)
        future = ref.shift(-FORWARD_BARS)
        sample = df[feature_cols].select_dtypes(include=[np.number]).iloc[:: max(len(df) // 2000, 1)]
        fut_s = future.reindex(sample.index)
        for c in sample.columns[: min(80, len(sample.columns))]:
            s = sample[c]
            if s.notna().sum() < 30 or fut_s.notna().sum() < 30:
                continue
            corr = s.corr(fut_s)
            if corr is not None and abs(corr) > 0.995:
                # High corr with future close is suspicious unless it's also high with current
                corr_now = s.corr(ref.reindex(sample.index))
                if corr_now is None or abs(corr) > abs(corr_now) + 0.02:
                    suspicious.append(c)

    ok = len(leaked) == 0 and len(suspicious) == 0
    return {
        "ok": ok,
        "leaked_label_cols": leaked,
        "suspicious_future_corr": suspicious,
        "n_features": len(feature_cols),
    }


def naive_baseline_accuracy(df: pd.DataFrame, label_col: str = "label_up") -> dict:
    """
    Naive baselines on the same rows used for evaluation:
      - persistence: sign(ret_1m) predicts next label_up
      - always_up: always predict 1
      - always_majority: train-less majority of label
    """
    if label_col not in df.columns or "ret_1m" not in df.columns:
        return {"persistence_acc": np.nan, "always_up_acc": np.nan, "majority_acc": np.nan}

    y = df[label_col].astype(float)
    valid = y.notna()
    y = y.loc[valid]
    if y.empty:
        return {"persistence_acc": np.nan, "always_up_acc": np.nan, "majority_acc": np.nan}

    persist = (np.sign(df.loc[valid, "ret_1m"].fillna(0)) > 0).astype(float)
    persistence_acc = float((persist == y).mean())
    always_up_acc = float((y == 1).mean())  # accuracy of always predicting up
    maj = 1.0 if always_up_acc >= 0.5 else 0.0
    majority_acc = float((y == maj).mean())
    return {
        "persistence_acc": persistence_acc,
        "always_up_acc": always_up_acc,
        "majority_acc": majority_acc,
        "base_rate_up": float(always_up_acc),
    }


def sharpe_from_daily(daily_pnl: pd.Series, ann_factor: float = 252.0) -> float:
    """Daily PnL Sharpe (mean/std * sqrt(ann_factor)). NaN if <2 days or zero vol."""
    s = daily_pnl.dropna()
    if len(s) < 2:
        return float("nan")
    std = float(s.std(ddof=1))
    if std <= 1e-12:
        return float("nan")
    return float(s.mean() / std * np.sqrt(ann_factor))
