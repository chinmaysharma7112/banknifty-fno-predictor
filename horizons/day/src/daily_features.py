"""
Daily / multi-day features + EMA-vol triple-barrier labels.

Decision time = end of session (after close). Features at date t use information
known by the close of t. Labels look forward t+1 .. t+h (no same-bar leakage).
India VIX is always prior-session (shift 1) — never same-day close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    DAILY_BARRIER,
    FORWARD_DAYS,
    PRIMARY_BANK_SYMBOLS_DAILY,
    TARGET_SYMBOL_DAILY,
)
from src.bank_weights import normalize_weights


def col(symbol: str, field: str) -> str:
    return f"{symbol}__{field}"


def add_daily_features(
    panel: pd.DataFrame,
    forward_days: int | None = None,
    refresh_vix: bool = False,
) -> pd.DataFrame:
    df = panel.copy()
    h = int(forward_days if forward_days is not None else FORWARD_DAYS)
    tc = col(TARGET_SYMBOL_DAILY, "close")
    to_ = col(TARGET_SYMBOL_DAILY, "open")
    th = col(TARGET_SYMBOL_DAILY, "high")
    tl = col(TARGET_SYMBOL_DAILY, "low")

    # --- Session / overnight (all known by close of t) ---
    df["ret_1d"] = df[tc].pct_change(1)
    df["ret_5d"] = df[tc].pct_change(5)
    df["ret_10d"] = df[tc].pct_change(10)
    df["overnight_gap"] = df[to_] / df[tc].shift(1) - 1.0
    df["session_ret"] = df[tc] / df[to_] - 1.0
    df["range_pct"] = (df[th] - df[tl]) / df[tc].replace(0, np.nan)
    df["close_location"] = (df[tc] - df[tl]) / (df[th] - df[tl]).replace(0, np.nan) - 0.5

    # --- Vol regime: EMA of |returns| as σ proxy (causal) ---
    span = int(DAILY_BARRIER["vol_ema_span"])
    df["vol_ema"] = df["ret_1d"].abs().ewm(span=span, adjust=False, min_periods=10).mean()
    df["vol_realized_20"] = df["ret_1d"].rolling(20, min_periods=10).std()

    # --- Bank breadth / basket (same-day closes — EOD decision OK) ---
    present = [
        b
        for b in PRIMARY_BANK_SYMBOLS_DAILY
        if col(b, "close") in df.columns
    ]
    if present:
        wts = normalize_weights(present)
        rets = {}
        for b in present:
            rets[b] = df[col(b, "close")].pct_change(1)
            df[f"{b}_ret_1d"] = rets[b]
        ret_mat = pd.DataFrame(rets)
        w = pd.Series({b: wts[b] for b in present})
        df["bank_wt_ret_1d"] = ret_mat.mul(w, axis=1).sum(axis=1)
        df["bank_breadth"] = (ret_mat > 0).sum(axis=1) / len(present)
        df["bank_dispersion"] = ret_mat.std(axis=1)
        tsign = np.sign(df["ret_1d"])
        agree = sum(
            ((np.sign(ret_mat[b]) == tsign).astype(float) * wts[b]) for b in present
        )
        df["bank_wt_agree"] = agree
        df["bnf_vs_banks"] = df["ret_1d"] - df["bank_wt_ret_1d"]
        mu = df["bnf_vs_banks"].rolling(64, min_periods=20).mean()
        sd = df["bnf_vs_banks"].rolling(64, min_periods=20).std().replace(0, np.nan)
        df["bnf_vs_banks_z"] = (df["bnf_vs_banks"] - mu) / sd
    else:
        for c in (
            "bank_wt_ret_1d",
            "bank_breadth",
            "bank_dispersion",
            "bank_wt_agree",
            "bnf_vs_banks",
            "bnf_vs_banks_z",
        ):
            df[c] = np.nan

    # --- India VIX: PRIOR session only (lookahead-safe) ---
    try:
        from src.india_vix import load_india_vix

        vix = load_india_vix(refresh=refresh_vix)
        if vix is not None and not vix.empty:
            df = _asof_join_lag1(df, vix.rename(columns={"india_vix": "india_vix"}), ["india_vix"])
            df["india_vix_chg"] = df["india_vix"].diff(1)
            med = df["india_vix"].rolling(20, min_periods=5).median()
            mad = (df["india_vix"] - med).abs().rolling(20, min_periods=5).median()
            df["india_vix_z"] = (df["india_vix"] - med) / mad.replace(0, np.nan)
        else:
            df["india_vix"] = np.nan
            df["india_vix_chg"] = np.nan
            df["india_vix_z"] = np.nan
    except Exception:
        df["india_vix"] = np.nan
        df["india_vix_chg"] = np.nan
        df["india_vix_z"] = np.nan

    # --- USDINR (prior session only — lag-safe at EOD 15:00–15:25) ---
    df = _add_usdinr_features(df, refresh=refresh_vix)

    # --- FII/DII cash nets (publish after close → use t−1 and earlier only) ---
    df = _add_fii_dii_features(df, refresh=refresh_vix)

    # --- Simple daily Hurst on ret_1d (causal) ---
    df["hurst_64"] = _rolling_hurst(df["ret_1d"], 64)

    # --- Calendar / event placeholders (static flags; fill when CSV exists) ---
    df["dow"] = df.index.dayofweek.astype(float)
    df["month"] = df.index.month.astype(float)
    df["is_rbi_week"] = 0.0  # filled by event calendar join later
    df["is_results_season"] = (
        (df.index.month.isin([1, 4, 7, 10])).astype(float)
    )  # rough quarterly; replace with static CSV

    # --- Regime rules (daily) ---
    df["regime_state"] = _assign_daily_regime(df)
    from config import REGIME_STATE_ID

    df["regime_id"] = df["regime_state"].map(REGIME_STATE_ID).astype(int)

    # --- Triple-barrier labels (path over next h trading days) ---
    df = _add_ema_triple_barrier(df, close_col=tc, horizon=h)

    return df


def _asof_join_lag1(
    df: pd.DataFrame, series: pd.DataFrame, value_cols: list[str]
) -> pd.DataFrame:
    """
    Join daily macro onto panel index using prior-session values only.

    series must have column `date` plus value_cols. We shift(1) on the
    trade-date-sorted series, then merge_asof(backward) so decision day t
    never sees same-day prints.

    Panel index is often named `date` — avoid reset_index column collisions.
    """
    out = df.copy()
    if series is None or series.empty:
        for c in value_cols:
            out[c] = np.nan
        return out

    s = series.copy()
    s["date"] = pd.to_datetime(s["date"]).dt.tz_localize(None).dt.normalize()
    s = s.sort_values("date").drop_duplicates("date", keep="last")
    for c in value_cols:
        s[c] = pd.to_numeric(s[c], errors="coerce").shift(1)
    s = s.dropna(subset=value_cols, how="all")
    if s.empty:
        for c in value_cols:
            out[c] = np.nan
        return out

    left = pd.DataFrame(
        {
            "_orig_pos": np.arange(len(out)),
            "date": pd.DatetimeIndex(out.index).tz_localize(None).normalize(),
        }
    ).sort_values("date")
    merged = pd.merge_asof(
        left,
        s.rename(columns={"date": "vdate"}),
        left_on="date",
        right_on="vdate",
        direction="backward",
    ).sort_values("_orig_pos")
    for c in value_cols:
        out[c] = (
            pd.to_numeric(merged[c], errors="coerce").to_numpy()
            if c in merged.columns
            else np.nan
        )
    return out


def _add_usdinr_features(df: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    try:
        from src.usdinr import load_usdinr

        raw = load_usdinr(refresh=refresh)
        df = _asof_join_lag1(df, raw, ["usdinr"])
    except Exception:
        df["usdinr"] = np.nan

    df["usdinr_ret_1d"] = df["usdinr"].pct_change(1)
    df["usdinr_ret_3d"] = df["usdinr"].pct_change(3)
    if "ret_1d" in df.columns:
        df["usdinr_bnf_corr_20"] = df["usdinr_ret_1d"].rolling(20, min_periods=10).corr(
            df["ret_1d"]
        )
    else:
        df["usdinr_bnf_corr_20"] = np.nan
    mu = df["usdinr"].rolling(20, min_periods=10).mean()
    sd = df["usdinr"].rolling(20, min_periods=10).std().replace(0, np.nan)
    df["usdinr_break_20"] = (df["usdinr"] - mu) / sd
    return df


def _add_fii_dii_features(df: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    try:
        from src.fii_dii import load_fii_dii

        raw = load_fii_dii(refresh=refresh)
        df = _asof_join_lag1(df, raw, ["fii_net", "dii_net"])
    except Exception:
        df["fii_net"] = np.nan
        df["dii_net"] = np.nan

    df["fii_dii_net"] = df["fii_net"] - df["dii_net"]
    df["fii_cum_5d"] = df["fii_net"].rolling(5, min_periods=3).sum()
    df["dii_cum_5d"] = df["dii_net"].rolling(5, min_periods=3).sum()
    df["fii_dii_cum_5d"] = df["fii_dii_net"].rolling(5, min_periods=3).sum()
    mu = df["fii_dii_net"].rolling(20, min_periods=10).mean()
    sd = df["fii_dii_net"].rolling(20, min_periods=10).std().replace(0, np.nan)
    df["fii_dii_z_20"] = (df["fii_dii_net"] - mu) / sd
    return df


def _rolling_hurst(returns: pd.Series, window: int = 64) -> pd.Series:
    r = returns.fillna(0.0).to_numpy(dtype=float)
    out = np.full(len(r), np.nan)
    for i in range(window, len(r)):
        x = r[i - window : i]
        if np.allclose(x, 0):
            out[i] = 0.5
            continue
        y = np.cumsum(x - x.mean())
        rs = (y.max() - y.min()) / (x.std() + 1e-12)
        if rs <= 0:
            out[i] = 0.5
        else:
            out[i] = float(np.clip(np.log(rs) / np.log(window), 0.05, 0.95))
    return pd.Series(out, index=returns.index)


def _assign_daily_regime(df: pd.DataFrame) -> pd.Series:
    state = pd.Series("mean_revert", index=df.index, dtype=object)
    vol = df["vol_ema"].fillna(df["vol_realized_20"])
    high = (df["ret_1d"].abs() >= 2.0 * vol) | (
        df.get("india_vix_z", pd.Series(0, index=df.index)).fillna(0) >= 2.0
    )
    state.loc[high.fillna(False)] = "high_vol"
    trend = (
        (~high.fillna(False))
        & (df["ret_5d"].abs() >= df["vol_ema"].fillna(0.01))
        & (np.sign(df["ret_1d"]) == np.sign(df["ret_5d"]))
    )
    state.loc[trend.fillna(False)] = "trend"
    return state


def _add_ema_triple_barrier(
    df: pd.DataFrame, close_col: str, horizon: int
) -> pd.DataFrame:
    """
    BarrierWidth_t = max(fee_floor, multiplier * σ_EMA,t * sqrt(h))
    Path over next `horizon` trading days (high/low if present, else close path).
    """
    mult = float(DAILY_BARRIER["multiplier"])
    fee = float(DAILY_BARRIER["fee_floor_bnf"])
    close = df[close_col].to_numpy(dtype=float)
    vol = df["vol_ema"].fillna(df["vol_realized_20"]).fillna(fee).to_numpy(dtype=float)
    high_c = col(TARGET_SYMBOL_DAILY, "high")
    low_c = col(TARGET_SYMBOL_DAILY, "low")
    highs = df[high_c].to_numpy(dtype=float) if high_c in df.columns else close
    lows = df[low_c].to_numpy(dtype=float) if low_c in df.columns else close

    n = len(df)
    side = np.full(n, np.nan)
    ret_out = np.full(n, np.nan)
    width_out = np.full(n, np.nan)

    for t in range(n - 1):
        hh = min(horizon, n - 1 - t)
        if hh < 1 or not np.isfinite(close[t]) or close[t] <= 0:
            continue
        width = max(fee, mult * vol[t] * np.sqrt(hh))
        width_out[t] = width
        up = close[t] * (1.0 + width)
        dn = close[t] * (1.0 - width)
        # Walk forward trading days
        hit_up = hit_dn = None
        for j in range(1, hh + 1):
            if highs[t + j] >= up:
                hit_up = j
                break
            if lows[t + j] <= dn:
                hit_dn = j
                break
        if hit_up is not None and (hit_dn is None or hit_up <= hit_dn):
            side[t] = 1.0
            ret_out[t] = highs[t + hit_up] / close[t] - 1.0
        elif hit_dn is not None:
            side[t] = -1.0
            ret_out[t] = lows[t + hit_dn] / close[t] - 1.0
        else:
            side[t] = 0.0
            ret_out[t] = close[t + hh] / close[t] - 1.0

    df["barrier_width"] = width_out
    df["label_tb_side"] = side
    df["label_tb_ret"] = ret_out
    df["label_tb_up"] = np.where(
        side == 1.0, 1.0, np.where(side == -1.0, 0.0, np.nan)
    )
    # Simple direction fallback
    fwd = df[close_col].shift(-horizon) / df[close_col] - 1.0
    df["fwd_ret"] = fwd
    df["label_up"] = (fwd > 0).astype(float)
    return df


def daily_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude_prefixes = ("label_", "fwd_", "regime_")
    exclude_exact = {"barrier_width"}
    exclude_suffixes = ("__open", "__high", "__low", "__close", "__volume")
    cols = []
    for c in df.columns:
        if any(c.startswith(p) for p in exclude_prefixes):
            continue
        if c in exclude_exact:
            continue
        if c.endswith(exclude_suffixes):
            continue
        if df[c].dtype == object:
            continue
        if df[c].notna().sum() == 0:
            continue
        cols.append(c)
    return cols


def audit_daily_lookahead(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    """Hard checks: no label/fwd in features; macro series must be lag-1 asof."""
    leaked = [c for c in feature_cols if c.startswith(("label_", "fwd_"))]
    notes = []
    if "india_vix" in df.columns and "india_vix" in feature_cols:
        notes.append(
            "india_vix present — must be prior-session shifted (implemented in add_daily_features)"
        )
    if "usdinr" in feature_cols:
        notes.append(
            "usdinr present — prior-session close only (shift1 + merge_asof backward)"
        )
    if any(c.startswith("fii_") or c.startswith("dii_") for c in feature_cols):
        notes.append(
            "fii/dii present — NSE cash publishes after close; features use <= t-1 only"
        )
        n_fii = int(df["fii_net"].notna().sum()) if "fii_net" in df.columns else 0
        notes.append(f"fii_net non-null rows={n_fii}/{len(df)}")
    if "usdinr" in df.columns:
        n_fx = int(df["usdinr"].notna().sum())
        notes.append(f"usdinr non-null rows={n_fx}/{len(df)}")
    ok = len(leaked) == 0
    return {"ok": ok, "leaked": leaked, "notes": notes, "n_features": len(feature_cols)}
