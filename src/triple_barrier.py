"""Vol-scaled triple-barrier labeling (AFML Ch.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FORWARD_BARS, OPTION_MODEL, TARGET_SYMBOL


def col(symbol: str, field: str) -> str:
    return f"{symbol}__{field}"


def add_triple_barrier_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Path-dependent labels over [t+1, t+max_bars]:
      upper / lower barriers = pt_mult / sl_mult * vol * sqrt(h)
      time barrier = max_bars

    Outputs:
      label_tb_up   — 1 if upper hit first, 0 if lower hit first (NaN on timeout)
      label_tb_side — 1 / -1 / 0 (timeout)
      label_tb_ret  — return at barrier touch (or at timeout)
    """
    close_c = col(TARGET_SYMBOL, "close")
    if close_c not in df.columns:
        df["label_tb_up"] = np.nan
        df["label_tb_side"] = np.nan
        df["label_tb_ret"] = np.nan
        return df

    max_bars = int(OPTION_MODEL.get("tb_max_bars", FORWARD_BARS))
    pt_mult = float(OPTION_MODEL.get("tb_pt_mult", 1.0))
    sl_mult = float(OPTION_MODEL.get("tb_sl_mult", 1.0))
    min_barrier = float(OPTION_MODEL.get("fee_edge_ret", 0.0008))

    close = df[close_c].to_numpy(dtype=float)
    if "forecast_vol" in df.columns:
        vol = df["forecast_vol"].fillna(df.get("vol_15m", pd.Series(np.nan, index=df.index)))
    else:
        vol = df["vol_15m"] if "vol_15m" in df.columns else pd.Series(np.nan, index=df.index)
    vol = vol.fillna(vol.median() if vol.notna().any() else min_barrier).to_numpy(dtype=float)

    n = len(df)
    side = np.full(n, np.nan)
    ret_out = np.full(n, np.nan)
    # Vectorized-ish loop; n~15k is fine
    for t in range(n - 1):
        h = min(max_bars, n - 1 - t)
        if h < 1 or not np.isfinite(close[t]) or close[t] <= 0:
            continue
        # Barrier width scales with vol * sqrt(horizon); floor at fee edge
        width = max(pt_mult * vol[t] * np.sqrt(h), min_barrier)
        width_sl = max(sl_mult * vol[t] * np.sqrt(h), min_barrier)
        up = close[t] * (1.0 + width)
        dn = close[t] * (1.0 - width_sl)
        path = close[t + 1 : t + 1 + h]
        if len(path) == 0:
            continue
        hit_up = np.where(path >= up)[0]
        hit_dn = np.where(path <= dn)[0]
        first_up = int(hit_up[0]) if len(hit_up) else None
        first_dn = int(hit_dn[0]) if len(hit_dn) else None
        if first_up is not None and (first_dn is None or first_up <= first_dn):
            side[t] = 1.0
            ret_out[t] = path[first_up] / close[t] - 1.0
        elif first_dn is not None:
            side[t] = -1.0
            ret_out[t] = path[first_dn] / close[t] - 1.0
        else:
            side[t] = 0.0
            ret_out[t] = path[-1] / close[t] - 1.0

    df["label_tb_side"] = side
    df["label_tb_ret"] = ret_out
    # Binary for CE-style training: upper-first only (drop timeouts as 0 or nan)
    # Use nan for timeout so they can be excluded from fit if desired
    tb_up = np.where(side == 1.0, 1.0, np.where(side == -1.0, 0.0, np.nan))
    df["label_tb_up"] = tb_up
    # Fee-aware TB: require |ret| at touch >= fee edge when labeled
    edge = float(OPTION_MODEL.get("fee_edge_ret", 0.0008))
    df["label_tb_edge_up"] = np.where(
        (side == 1.0) & (ret_out >= edge),
        1.0,
        np.where(side == -1.0, 0.0, np.nan),
    )
    return df
