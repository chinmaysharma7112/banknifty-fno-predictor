"""
Bank Nifty daily / multi-day predictor — standalone config.

Sibling of banknifty-fno-predictor (intraday OHLC / paper-live). Do not merge stacks.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "output" / "models"
DIAG_DIR = PROJECT_ROOT / "output" / "diagnostics"

TARGET_SYMBOL = "BANKNIFTY_FUT"
TARGET_SYMBOL_DAILY = TARGET_SYMBOL

PRIMARY_BANK_SYMBOLS = [
    "HDFCBANK_FUT",
    "ICICIBANK_FUT",
    "SBIN_FUT",
    "KOTAKBANK_FUT",
    "AXISBANK_FUT",
    "BANKBARODA_FUT",
    "PNB_FUT",
    "CANBK_FUT",
    "UNIONBANK_FUT",
    "FEDERALBNK_FUT",
    "INDUSINDBK_FUT",
    "AUBANK_FUT",
    "IDFCFIRSTB_FUT",
    "YESBANK_FUT",
]
PRIMARY_BANK_SYMBOLS_DAILY = list(PRIMARY_BANK_SYMBOLS)

# --- Horizon & labels ---
FORWARD_DAYS = 2  # vertical barrier; sweep {1, 3, 5} later without retuning other knobs
DAILY_BARRIER = {
    "vol_ema_span": 20,
    "multiplier": 1.0,
    "fee_floor_bnf": 0.00021,
    "min_premium_inr": 100.0,
    "rt_cost_inr": 55.0,
}

DAILY_EXECUTION = {
    "signal_start": "15:00",
    "signal_end": "15:25",
    "product": "NRML",
    "max_lots": 1,
}

DAILY_WALK_FORWARD = {
    "train_months": 24,
    "test_months": 3,
    "min_train_rows": 400,
    "purge_days": FORWARD_DAYS,
    "embargo_days": FORWARD_DAYS,
    "use_purged_train": True,
}

DAILY_LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.01,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 50,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 150,
    "verbose": -1,
    "random_state": 42,
}

DAILY_LGBM_REGIME_PARAMS = {
    **{k: v for k, v in DAILY_LGBM_PARAMS.items() if k not in ("objective", "metric")},
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
}

DAILY_TRADING = {
    "confidence_threshold": 0.55,
    "min_bank_agreement": 8,
    "brokerage_per_order": 20.0,
    "lot_size": 15,
}

DAILY_DSR_TRIALS = {
    "n_trials": 20,
    "sr_trials_var": None,
}

DAILY_DATA = DATA_DIR / "kite" / "history_max_day.csv"
DAILY_MODEL_DIR = MODEL_DIR / "daily"
DAILY_DIAG_DIR = DIAG_DIR

# Daily regime labels for LGBM multiclass (not the intraday HMM)
REGIME = {
    "tradeable_states": ["trend", "mean_revert"],
}
REGIME_STATES = ("high_vol", "trend", "mean_revert")
REGIME_STATE_ID = {"high_vol": 0, "trend": 1, "mean_revert": 2}

DAILY_FEATURE_AVAILABILITY = {
    "ret_1d": ("prior close→today close", "next session decision uses completed day"),
    "overnight_gap": ("prior close→today open", "known at open; EOD model uses same-day open (safe)"),
    "session_ret": ("today open→today close", "EOD only — after close; for next-day entry use lag_1"),
    "range_pct": ("today H-L / close", "EOD — lag for next-day features"),
    "vol_ema_20": ("EMA of |ret_1d| or std", "uses data through t; label starts at t — OK if no same-bar future"),
    "india_vix": ("Yahoo daily close", "MUST use shift(1) — prior session only"),
    "bank_breadth": ("same-day bank closes vs BNF", "EOD panel — for signal at t use closes of t (decision after close)"),
    "bnf_vs_banks": ("same-day", "EOD after close"),
    "hurst_64": ("rolling daily returns", "causal rolling ending at t"),
    "usdinr": ("Yahoo USDINR=X daily close", "MUST use shift(1) — prior session only at 15:00–15:25"),
    "usdinr_ret_1d": ("lagged usdinr pct_change", "derived from prior-session series"),
    "usdinr_ret_3d": ("lagged usdinr 3d pct_change", "derived from prior-session series"),
    "usdinr_bnf_corr_20": ("rolling corr(usdinr_ret_1d, ret_1d)", "causal on lagged FX + panel ret"),
    "usdinr_break_20": ("z-score vs 20d mean of lagged usdinr", "prior-session series only"),
    "fii_net": ("NSE cash FII/FPI net ₹ Cr", "publishes after close; feature uses ≤ t-1 only"),
    "dii_net": ("NSE cash DII net ₹ Cr", "publishes after close; feature uses ≤ t-1 only"),
    "fii_dii_net": ("fii_net − dii_net", "lagged nets only"),
    "fii_cum_5d": ("rolling 5d sum fii_net", "lagged"),
    "dii_cum_5d": ("rolling 5d sum dii_net", "lagged"),
    "fii_dii_cum_5d": ("rolling 5d sum fii_dii_net", "lagged"),
    "fii_dii_z_20": ("20d z of fii_dii_net", "lagged"),
}
