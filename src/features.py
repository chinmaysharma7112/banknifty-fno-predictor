"""Feature engineering for 2-minute Bank Nifty FNO prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    BANK_AUX_CUTOFF,
    EXTRA_BANK_SYMBOLS,
    FORWARD_BARS,
    OPTION_MODEL,
    OPTION_SYMBOLS,
    PRIMARY_BANK_SYMBOLS,
    REGIME,
    REGIME_STATE_ID,
    REGIME_STATES,
    TARGET_SYMBOL,
)
from src.bank_weights import normalize_weights


def col(symbol: str, field: str) -> str:
    return f"{symbol}__{field}"


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Build lag-only features from aligned 1-minute panel."""
    df = panel.copy()
    target_close = col(TARGET_SYMBOL, "close")

    if target_close not in df.columns:
        raise ValueError(f"Missing target column: {target_close}")

    # Core returns on Bank Nifty future
    for window in (1, 2, 5, 10, 15):
        df[f"ret_{window}m"] = df[target_close].pct_change(window)

    # Rolling volatility
    df["vol_5m"] = df["ret_1m"].rolling(5).std()
    df["vol_15m"] = df["ret_1m"].rolling(15).std()

    # Volume z-score (20-bar)
    vol_col = col(TARGET_SYMBOL, "volume")
    if vol_col in df.columns:
        vol_mean = df[vol_col].rolling(20).mean()
        vol_std = df[vol_col].rolling(20).std()
        z = (df[vol_col] - vol_mean) / vol_std.replace(0, np.nan)
        df["volume_zscore"] = z.fillna(0.0)
    else:
        df["volume_zscore"] = 0.0

    # Bid-ask spread proxy
    bid_col = col(TARGET_SYMBOL, "bid")
    ask_col = col(TARGET_SYMBOL, "ask")
    if bid_col in df.columns and ask_col in df.columns:
        mid = (df[bid_col] + df[ask_col]) / 2.0
        df["spread_pct"] = (df[ask_col] - df[bid_col]) / mid.replace(0, np.nan)
    else:
        df["spread_pct"] = np.nan

    # Basis: future - spot
    spot_col = col(TARGET_SYMBOL, "spot")
    if spot_col in df.columns:
        df["basis"] = df[target_close] - df[spot_col]
        df["basis_chg_1m"] = df["basis"].diff(1)
        df["basis_chg_5m"] = df["basis"].diff(5)
    else:
        df["basis"] = np.nan
        df["basis_chg_1m"] = np.nan
        df["basis_chg_5m"] = np.nan

    # OI change on future
    oi_col = col(TARGET_SYMBOL, "oi")
    if oi_col in df.columns:
        df["oi_chg_1m"] = df[oi_col].diff(1)
        df["oi_chg_5m"] = df[oi_col].diff(5)
    else:
        df["oi_chg_1m"] = np.nan
        df["oi_chg_5m"] = np.nan

    # ATM options: premium momentum, IV/OI, PCR
    ce_close = col(OPTION_SYMBOLS[0], "close")
    pe_close = col(OPTION_SYMBOLS[1], "close")
    has_ce = ce_close in df.columns and df[ce_close].notna().sum() > 0
    has_pe = pe_close in df.columns and df[pe_close].notna().sum() > 0

    iv_values = []
    for opt_symbol in OPTION_SYMBOLS:
        iv_c = col(opt_symbol, "iv")
        oi_c = col(opt_symbol, "oi")
        close_c = col(opt_symbol, "close")
        if close_c in df.columns:
            df[f"{opt_symbol}_ret_1m"] = df[close_c].pct_change(1)
            df[f"{opt_symbol}_ret_2m"] = df[close_c].pct_change(2)
            df[f"{opt_symbol}_ret_5m"] = df[close_c].pct_change(5)
        if iv_c in df.columns:
            iv_values.append(df[iv_c])
            df[f"{opt_symbol}_iv_chg_5m"] = df[iv_c].diff(5)
        if oi_c in df.columns:
            df[f"{opt_symbol}_oi_chg_5m"] = df[oi_c].diff(5)
            df[f"{opt_symbol}_oi_chg_1m"] = df[oi_c].diff(1)

    if has_ce and has_pe:
        df["ce_pe_premium_ratio"] = df[ce_close] / df[pe_close].replace(0, np.nan)
        df["straddle_cost"] = df[ce_close] + df[pe_close]
        df["straddle_chg_5m"] = df["straddle_cost"].pct_change(5)
        ce_iv = col(OPTION_SYMBOLS[0], "iv")
        pe_iv = col(OPTION_SYMBOLS[1], "iv")
        if ce_iv in df.columns and pe_iv in df.columns:
            df["iv_skew_ce_pe"] = df[ce_iv] - df[pe_iv]
        ce_oi = col(OPTION_SYMBOLS[0], "oi")
        pe_oi = col(OPTION_SYMBOLS[1], "oi")
        if ce_oi in df.columns and pe_oi in df.columns:
            df["oi_pcr"] = df[pe_oi] / df[ce_oi].replace(0, np.nan)
        if "ret_1m" in df.columns:
            df["ce_delta_proxy"] = df[f"{OPTION_SYMBOLS[0]}_ret_1m"] / df["ret_1m"].replace(
                0, np.nan
            )
            df["pe_delta_proxy"] = df[f"{OPTION_SYMBOLS[1]}_ret_1m"] / df["ret_1m"].replace(
                0, np.nan
            )

    if iv_values:
        df["atm_iv"] = pd.concat(iv_values, axis=1).mean(axis=1)
        df["iv_chg_5m"] = df["atm_iv"].diff(5)
    else:
        df["atm_iv"] = np.nan
        df["iv_chg_5m"] = np.nan

    # PCR proxy from ATM CE/PE volume
    ce_vol = col(OPTION_SYMBOLS[0], "volume")
    pe_vol = col(OPTION_SYMBOLS[1], "volume")
    if ce_vol in df.columns and pe_vol in df.columns:
        df["pcr"] = df[pe_vol] / df[ce_vol].replace(0, np.nan)
        df["pcr_chg_5m"] = df["pcr"].diff(5)
    else:
        df["pcr"] = np.nan
        df["pcr_chg_5m"] = np.nan

    # Lead-lag: all primary banks + extras until 2022 cutoff
    for bank in PRIMARY_BANK_SYMBOLS + EXTRA_BANK_SYMBOLS:
        bank_close = col(bank, "close")
        if bank_close in df.columns:
            df[f"{bank}_ret_1m"] = df[bank_close].pct_change(1)
            df[f"{bank}_ret_2m"] = df[bank_close].pct_change(2)

    # Free-float weighted bank basket vs BNF (14-bank index proxy)
    _add_weighted_bank_features(df)

    # Orthogonal bank factors (causal rolling PCA loadings × current returns)
    _add_bank_pca_features(df)

    # Time-of-day bucket
    minutes = df.index.hour * 60 + df.index.minute
    df["minute_of_day"] = minutes
    df["is_mid_session"] = ((minutes >= 10 * 60 + 30) & (minutes <= 14 * 60 + 45)).astype(int)

    # Microstructure proxy when depth unavailable
    high_c = col(TARGET_SYMBOL, "high")
    low_c = col(TARGET_SYMBOL, "low")
    if high_c in df.columns and low_c in df.columns:
        rng = (df[high_c] - df[low_c]).replace(0, np.nan)
        df["bar_position"] = (df[target_close] - df[low_c]) / rng - 0.5
    else:
        df["bar_position"] = np.nan

    # Profit maths: GARCH/EWMA, India VIX, Black-76 IV/skew, richer PCR/OI
    if OPTION_MODEL.get("use_vol_math", True):
        from src.profit_math import add_profit_math_features

        df = add_profit_math_features(df, refresh_vix=False)

    # Forward labels: BNF direction + CE/PE premium + fee-aware edge
    edge = float(OPTION_MODEL.get("fee_edge_ret", 0.0008))
    fwd_close = df[target_close].shift(-FORWARD_BARS)
    fwd_ret = (fwd_close - df[target_close]) / df[target_close]
    label_cols = {
        "fwd_close": fwd_close,
        "fwd_ret": fwd_ret,
        "label_up": (fwd_ret > 0).astype(int),
        "label_edge_up": (fwd_ret >= edge).astype(int),
        "label_edge_dn": (fwd_ret <= -edge).astype(int),
    }
    if has_ce:
        fwd_ce = df[ce_close].shift(-FORWARD_BARS)
        ce_ret = (fwd_ce - df[ce_close]) / df[ce_close].replace(0, np.nan)
        label_cols["fwd_ce"] = fwd_ce
        label_cols["label_ce_up"] = (fwd_ce > df[ce_close]).astype(int)
        label_cols["label_ce_edge"] = (ce_ret >= 0.10).astype(int)
    if has_pe:
        fwd_pe = df[pe_close].shift(-FORWARD_BARS)
        pe_ret = (fwd_pe - df[pe_close]) / df[pe_close].replace(0, np.nan)
        label_cols["fwd_pe"] = fwd_pe
        label_cols["label_pe_up"] = (fwd_pe > df[pe_close]).astype(int)
        label_cols["label_pe_edge"] = (pe_ret >= 0.10).astype(int)

    label_df = pd.DataFrame(label_cols, index=df.index)
    overlap = [c for c in label_df.columns if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    df = pd.concat([base, label_df], axis=1)

    df["label_up_train"] = _training_label(df)

    # Vol-scaled triple-barrier labels (path-dependent; not IID-overlapping fixed threshold)
    if OPTION_MODEL.get("use_triple_barrier", True):
        from src.triple_barrier import add_triple_barrier_labels

        df = add_triple_barrier_labels(df)
        # Prefer TB for training label when enough resolved barriers
        if "label_tb_up" in df.columns and df["label_tb_up"].notna().sum() >= 500:
            if OPTION_MODEL.get("prefer_triple_barrier_label", True):
                df["label_up_train"] = df["label_tb_up"].where(
                    df["label_tb_up"].notna(), df["label_up_train"]
                )

    # Multi-state regime (trend / mean_revert / high_vol)
    regime_state = assign_regime_states(df)
    tradeable = set(REGIME.get("tradeable_states", ["trend", "mean_revert"]))
    regime_df = pd.DataFrame(
        {
            "regime_state": regime_state,
            "regime_id": regime_state.map(REGIME_STATE_ID).astype(int),
            # Backward-compat: regime_calm == 1 means tradeable state (not high_vol)
            "regime_calm": regime_state.isin(tradeable).astype(int),
        },
        index=df.index,
    )
    overlap = [c for c in regime_df.columns if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    df = pd.concat([base, regime_df], axis=1)

    # Risk maths that depend on regime (Hurst fit, entry_risk_score)
    if OPTION_MODEL.get("use_vol_math", True) or OPTION_MODEL.get("use_risk_math", True):
        from src.profit_math import add_post_regime_risk_features

        df = add_post_regime_risk_features(df)

    return df


def assign_regime_states(df: pd.DataFrame) -> pd.Series:
    """
    Rule-based 3-state regime labels for supervised multiclass:
      high_vol     — unstable / wide bars / volume spike
      trend        — aligned short-horizon momentum
      mean_revert  — stretch / opposing short vs medium move
    """
    n = len(df)
    state = pd.Series(["mean_revert"] * n, index=df.index, dtype=object)

    r1 = df["ret_1m"] if "ret_1m" in df.columns else pd.Series(0.0, index=df.index)
    r5 = df["ret_5m"] if "ret_5m" in df.columns else pd.Series(0.0, index=df.index)
    r10 = df["ret_10m"] if "ret_10m" in df.columns else r5
    vol15 = df["vol_15m"] if "vol_15m" in df.columns else pd.Series(0.0, index=df.index)
    vz = df["volume_zscore"] if "volume_zscore" in df.columns else pd.Series(0.0, index=df.index)
    iv = df["iv_chg_5m"] if "iv_chg_5m" in df.columns else pd.Series(0.0, index=df.index)

    high = (
        (r1.abs() >= REGIME.get("high_vol_ret_1m", 0.0012))
        | (r5.abs() >= REGIME.get("high_vol_ret_5m", 0.0030))
        | (vol15.fillna(0) >= REGIME.get("high_vol_vol_15m", 0.0009))
        | (vz.abs().fillna(0) >= REGIME.get("high_vol_volume_z", 2.0))
        | (iv.abs().fillna(0) >= REGIME.get("high_vol_iv_chg_5m", 0.025))
    )
    # India VIX / GARCH spike → high_vol
    if "india_vix_z" in df.columns:
        high = high | (df["india_vix_z"].fillna(0) >= 2.0)
    if "vol_spike" in df.columns:
        high = high | (df["vol_spike"].fillna(0) == 1)
    if "forecast_vol" in df.columns and "vol_15m" in df.columns:
        high = high | (
            df["forecast_vol"].fillna(0) >= REGIME.get("high_vol_vol_15m", 0.0009) * 1.3
        )
    state.loc[high.fillna(False)] = "high_vol"

    # Trend: same-sign momentum, enough 5m move, not high_vol
    align = (np.sign(r1) == np.sign(r5)) & (np.sign(r1) != 0)
    if REGIME.get("trend_require_10m_align", True):
        align = align & (np.sign(r5) == np.sign(r10))
    strong = r5.abs() >= REGIME.get("trend_min_ret_5m", 0.00035)
    # Prefer bank-weighted agreement when available
    if "bank_wt_agree" in df.columns:
        align = align & (df["bank_wt_agree"].fillna(0) >= 0.45)
    trend = (~high.fillna(False)) & align.fillna(False) & strong.fillna(False)
    state.loc[trend] = "trend"

    # Remainder stays mean_revert (stretch / mixed signs / weak drift)
    # Explicit mean-revert cue: 1m flips against 5–10m
    flip = (~high.fillna(False)) & (~trend) & (
        (np.sign(r1) != np.sign(r5)) | (np.sign(r1) != np.sign(r10))
    )
    state.loc[flip.fillna(False)] = "mean_revert"

    return state


def _add_weighted_bank_features(df: pd.DataFrame) -> None:
    """Index-weight bank returns, agreement, dispersion, BNF divergence."""
    present = [b for b in PRIMARY_BANK_SYMBOLS if f"{b}_ret_1m" in df.columns]
    if not present:
        df["bank_wt_ret_1m"] = np.nan
        df["bank_wt_agree"] = np.nan
        df["bank_dispersion"] = np.nan
        df["bnf_vs_banks"] = np.nan
        df["bnf_vs_banks_z"] = np.nan
        df["bank_breadth"] = np.nan
        return

    wts = normalize_weights(present)
    ret_mat = pd.DataFrame({b: df[f"{b}_ret_1m"] for b in present})
    w = pd.Series({b: wts[b] for b in present})
    # Weighted return of basket
    df["bank_wt_ret_1m"] = ret_mat.mul(w, axis=1).sum(axis=1)
    # Breadth: fraction of banks up
    df["bank_breadth"] = (ret_mat > 0).sum(axis=1) / len(present)
    # Dispersion: cross-sectional std of bank returns
    df["bank_dispersion"] = ret_mat.std(axis=1)
    # Weighted agreement with BNF sign
    if "ret_1m" in df.columns:
        tsign = np.sign(df["ret_1m"])
        agree_w = pd.Series(0.0, index=df.index)
        for b in present:
            same = (np.sign(ret_mat[b]) == tsign).astype(float)
            agree_w += same * wts[b]
        df["bank_wt_agree"] = agree_w
        df["bnf_vs_banks"] = df["ret_1m"] - df["bank_wt_ret_1m"]
        # Rolling z-score of BNF vs basket spread (mean-reversion cue)
        spread = df["bnf_vs_banks"]
        mu = spread.rolling(64, min_periods=20).mean()
        sd = spread.rolling(64, min_periods=20).std().replace(0, np.nan)
        df["bnf_vs_banks_z"] = (spread - mu) / sd
    else:
        df["bank_wt_agree"] = np.nan
        df["bnf_vs_banks"] = np.nan
        df["bnf_vs_banks_z"] = np.nan


def _add_bank_pca_features(df: pd.DataFrame) -> None:
    """
    Causal bank factors: rolling covariance PCA on past window only,
    then project *current* bank returns onto top-k eigenvectors.
    Reduces 14 collinear bank rets → a few orthogonal components.
    """
    present = [b for b in PRIMARY_BANK_SYMBOLS if f"{b}_ret_1m" in df.columns]
    k = int(OPTION_MODEL.get("bank_pca_components", 3))
    win = int(OPTION_MODEL.get("bank_pca_window", 375))  # ~1 session
    for i in range(k):
        df[f"bank_pc{i+1}"] = np.nan
    if len(present) < k + 1 or not OPTION_MODEL.get("use_bank_pca", True):
        return

    mat = np.column_stack([df[f"{b}_ret_1m"].fillna(0.0).to_numpy(dtype=float) for b in present])
    n, d = mat.shape
    pcs = np.full((n, k), np.nan)
    # Recompute eigenvectors every `step` bars for speed
    step = max(30, win // 10)
    last_eig = None
    for t in range(win, n):
        if last_eig is None or (t - win) % step == 0:
            block = mat[t - win : t]
            # Drop near-constant cols
            cov = np.cov(block, rowvar=False)
            if not np.all(np.isfinite(cov)):
                continue
            try:
                eigvals, eigvecs = np.linalg.eigh(cov)
            except np.linalg.LinAlgError:
                continue
            # Largest k eigenvectors
            order = np.argsort(eigvals)[::-1][:k]
            last_eig = eigvecs[:, order]
        if last_eig is None:
            continue
        pcs[t] = mat[t] @ last_eig

    for i in range(k):
        df[f"bank_pc{i+1}"] = pcs[:, i]


def _training_label(df: pd.DataFrame) -> pd.Series:
    """
    Training target priority:
    1) CE premium edge (fee-aware) when enough CE rows
    2) CE premium up when option labels enabled
    3) BNF fee-aware edge up
    4) BNF label_up
    """
    use_prem = OPTION_MODEL.get("use_premium_labels", True)
    use_fee = OPTION_MODEL.get("use_fee_aware_labels", True)
    min_rows = OPTION_MODEL.get("min_option_rows", 500)
    ce_close = col(OPTION_SYMBOLS[0], "close")

    if use_prem and "label_ce_edge" in df.columns and ce_close in df.columns:
        if df[ce_close].notna().sum() >= min_rows:
            return df["label_ce_edge"].where(df[ce_close].notna(), df.get("label_edge_up", df["label_up"]))

    if use_prem and "label_ce_up" in df.columns and ce_close in df.columns:
        if df[ce_close].notna().sum() >= min_rows:
            return df["label_ce_up"].where(df[ce_close].notna(), df["label_up"])

    if use_fee and "label_edge_up" in df.columns:
        return df["label_edge_up"]

    return df["label_up"].copy()


def training_label_column(df: pd.DataFrame) -> str:
    """Which label column train_models should use."""
    if (
        OPTION_MODEL.get("prefer_triple_barrier_label", True)
        and "label_tb_up" in df.columns
        and df["label_tb_up"].notna().sum() >= 500
    ):
        return "label_tb_up"
    if "label_up_train" in df.columns:
        return "label_up_train"
    if OPTION_MODEL.get("use_fee_aware_labels", True) and "label_edge_up" in df.columns:
        return "label_edge_up"
    return "label_up"


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model feature columns (exclude labels and raw prices)."""
    exclude_prefixes = (
        "label_",
        "fwd_",
        "regime_",
    )
    exclude_exact = {"straddle_cost", "expected_move"}
    exclude_suffixes = ("__open", "__high", "__low", "__close", "__bid", "__ask", "__spot")
    drop_raw_banks = OPTION_MODEL.get("drop_raw_bank_rets", False)
    cols = []
    for c in df.columns.unique():
        if any(c.startswith(p) for p in exclude_prefixes):
            continue
        if c in exclude_exact:
            continue
        if c.endswith(exclude_suffixes):
            continue
        if c in {col(TARGET_SYMBOL, "volume"), col(TARGET_SYMBOL, "oi")}:
            continue
        if c.endswith("__volume") or c.endswith("__oi"):
            continue
        if df[c].dtype == "object":
            continue
        if df[c].notna().sum() == 0:
            continue
        # Optionally drop collinear raw bank returns (keep PCA + basket)
        if drop_raw_banks and c.endswith(("_ret_1m", "_ret_2m")):
            if any(c.startswith(f"{b}_") for b in PRIMARY_BANK_SYMBOLS):
                continue
        cols.append(c)
    return cols


def bank_agreement_score(df: pd.DataFrame) -> pd.Series:
    """Count primary banks agreeing with target 1m return sign; extras only until cutoff."""
    target_sign = np.sign(df["ret_1m"])
    agree = pd.Series(0, index=df.index, dtype=int)
    cutoff = pd.Timestamp(BANK_AUX_CUTOFF)

    for bank in PRIMARY_BANK_SYMBOLS:
        ret_col = f"{bank}_ret_1m"
        if ret_col in df.columns:
            agree += (np.sign(df[ret_col]) == target_sign).astype(int)

    for bank in EXTRA_BANK_SYMBOLS:
        ret_col = f"{bank}_ret_1m"
        if ret_col in df.columns:
            valid = df.index <= cutoff
            agree.loc[valid] += (
                np.sign(df.loc[valid, ret_col]) == target_sign.loc[valid]
            ).astype(int)

    return agree
