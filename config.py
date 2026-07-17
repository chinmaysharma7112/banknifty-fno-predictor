"""Configuration for Bank Nifty FNO 2-minute prediction pipeline."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
PUBLIC_DIR = DATA_DIR / "public"
MERGED_DIR = DATA_DIR / "merged"
MODEL_DIR = PROJECT_ROOT / "output" / "models"

# Primary instrument for labels and trading
TARGET_SYMBOL = "BANKNIFTY_FUT"

# Full Nifty Bank index (14 constituents as of 2026) — primary features + agreement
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

# Extra sector banks (not always in index) — features only until BANK_AUX_CUTOFF
BANK_AUX_CUTOFF = "2022-10-07 15:30:00"

EXTRA_BANK_SYMBOLS = [
    "BANDHANBNK_FUT",
    "MAHABANK_FUT",
    "RBLBANK_FUT",
    "BANKINDIA_FUT",
    "INDIANB_FUT",
]

# Legacy aliases (core 5 from aeron7 era)
BANK_SYMBOLS = PRIMARY_BANK_SYMBOLS[:5]

AUX_BANK_SYMBOLS = EXTRA_BANK_SYMBOLS

ALL_BANK_SYMBOLS = PRIMARY_BANK_SYMBOLS + EXTRA_BANK_SYMBOLS

OPTION_SYMBOLS = ["BANKNIFTY_ATM_CE", "BANKNIFTY_ATM_PE"]

ALL_SYMBOLS = [TARGET_SYMBOL, *ALL_BANK_SYMBOLS, *OPTION_SYMBOLS]

# Live core (Yahoo-safe): BNF + 8 banks
LIVE_CORE_SYMBOLS = [TARGET_SYMBOL, *PRIMARY_BANK_SYMBOLS]

# Live full (Kite): BNF + 8 banks + ATM CE/PE
LIVE_SYMBOLS = [*LIVE_CORE_SYMBOLS, *OPTION_SYMBOLS]

# Historical window for live-model training (excludes recent Yahoo overlap)
LIVE_TRAIN = {
    "months": 3,
    "exclude_recent_days": 7,
}

# Kite Connect training: real BNF FUT + banks + ATM options
KITE_TRAIN = {
    "days": 60,
    "exclude_recent_days": 1,
    "fetch_options": True,          # pull ATM CE/PE 1m candles when training/live
    "option_history_days": 60,      # max option backfill (weekly contract roll)
}

# Option-aware prediction (CE/PE premium labels when data present)
OPTION_MODEL = {
    "use_premium_labels": True,     # train on CE premium direction vs BNF-only
    "train_pe_model": True,         # separate PE premium model for SELL
    "min_option_rows": 500,         # need this many CE bars to switch label
    "strike_step": 100,             # Bank Nifty strike interval
    "use_fee_aware_labels": True,   # only label moves that can clear option fees
    "fee_edge_ret": 0.0008,         # ~0.08% BNF move ≈ room for ~Rs50 RT on OTM
    "use_calibrated_probs": True,   # isotonic calibration on held-out calm folds
    "calib_holdout_frac": 0.20,     # last 20% of calm rows for calibration
    "use_black76_features": True,   # Black-76 IV/skew/delta when CE/PE present
    "use_vol_math": True,           # GARCH/EWMA + India VIX + PCR enrich
    "use_risk_math": True,          # Hurst + AR residual + greek risk scores
    "atm_expiry_days": 14,          # approx T for Black-76 when expiry unknown
    "require_vol_edge": True,       # gate entries when expected move < fee barrier
    "require_entry_risk_ok": True,  # skip high IV-crush / shock / theta risk
    "require_hurst_fit": False,     # optional: only trade when Hurst matches regime
    "train_vol_model": True,        # LightGBM regressor on |fwd_ret|
    "use_hmm_regime": True,         # supervised HMM — causal forward filter only
    "use_meta_stacker": True,       # logistic meta on GBM+logit+vol+HMM outputs
    "use_meta_labeling": True,      # 2nd model: will primary direction call be correct?
    "meta_label_threshold": 0.55,   # min P(primary correct) to take trade
    "meta_label_min_rows": 400,     # skip meta-label fit below this holdout size
    "meta_label_shrink_k": 200,     # shrink P toward 0.5: w = n/(n+k)
    # Ablation: evaluate base CE/PE without gates/meta (bigger OOS sample)
    "loose_gates": False,           # if True: skip vol/risk/bank/meta gates
    "use_triple_barrier": True,     # vol-scaled PT/SL/time barriers
    "prefer_triple_barrier_label": True,
    "tb_max_bars": 2,               # time barrier (= FORWARD_BARS by default)
    "tb_pt_mult": 1.0,              # upper barrier = mult * forecast_vol * sqrt(h)
    "tb_sl_mult": 1.0,
    "use_sample_uniqueness": True,  # AFML uniqueness weights on overlapping labels
    "use_bank_pca": True,           # rolling PCA → bank_pc1..k (collinearity)
    "bank_pca_components": 3,
    "bank_pca_window": 375,
    "drop_raw_bank_rets": False,    # set True to feed only PCA + basket, not 14 banks
}

# Live strike picker — which CE/PE to buy among dozens on chain
STRIKE_SELECT = {
    "enabled": True,
    "balance_inr": 10000,           # max 1-lot premium you can pay (matches PAPER_CAPITALS)
    "strikes_each_side": 6,         # scan ATM ± 6 strikes (13 total per side)
    "min_premium": 25,              # skip illiquid penny options
    "max_premium": 900,             # skip very expensive deep ITM
    "min_oi": 500,                  # minimum open interest for liquidity
    "prefer_atm_weight": 1.0,       # scoring weight for ATM-ness
    "prefer_oi_weight": 0.35,
    "prefer_affordable_weight": 0.45,
    "prefer_confidence_weight": 0.5,
}

# 2-minute forward prediction horizon (in 1-min bars).
# Note: many features (VIX, Hurst, GARCH, bank basket) move on slower timescales —
# if WF Sharpe is weak, re-run with FORWARD_BARS in {5, 10} as a comparison.
FORWARD_BARS = 2

# Multi-state regime: high_vol / trend / mean_revert (replaces calm/chaos)
REGIME = {
    # Session gates (always applied)
    "exclude_open_minutes": 15,
    "exclude_close_minutes": 15,
    # high_vol triggers (any → high_vol)
    "high_vol_ret_1m": 0.0012,       # 0.12%
    "high_vol_ret_5m": 0.0030,       # 0.30%
    "high_vol_vol_15m": 0.0009,      # rolling 1m-std over 15 bars
    "high_vol_volume_z": 2.0,
    "high_vol_iv_chg_5m": 0.025,
    "max_spread_pct": 0.0005,
    # trend: aligned momentum, not high_vol
    "trend_min_ret_5m": 0.00035,
    "trend_require_10m_align": True,
    # mean_revert: stretch + flip (everything else that is not high_vol/trend)
    # Which states allow new directional entries
    "tradeable_states": ["trend", "mean_revert"],
    # Legacy aliases kept for older scripts
    "max_abs_return_1m": 0.0012,
    "max_abs_return_5m": 0.0030,
    "max_volume_zscore": 2.0,
    "max_iv_change_5m": 0.025,
}

REGIME_STATES = ("high_vol", "trend", "mean_revert")
REGIME_STATE_ID = {"high_vol": 0, "trend": 1, "mean_revert": 2}

# Calibrated fee-aware probs are rarer (~8% base rate); 0.85 almost never fires
TRADING = {
    "confidence_threshold": 0.25,  # strong vs ~8% edge base rate after calibration
    "min_bank_agreement": 8,       # of 14 primary banks same direction
    "brokerage_per_trade": 20.0,   # INR round trip
    "slippage_ticks": 1,
    "tick_size": 0.05,
    "lot_size": 15,                # Bank Nifty lot size (adjust if changed)
}

# Live monitor: faster polls + lower alert bar
MONITOR = {
    "poll_interval_seconds": 30,       # full 2-min model for NEW entries only
    "fast_interval_seconds": 5,        # stop-loss REST fallback
    "micro_interval_seconds": 2,       # bank-tick micro exit (in trade)
    "alert_confidence_threshold": 0.15,
    "data_cache_seconds": 25,          # reuse Yahoo/Kite REST between signal polls
    "data_cache_in_trade_seconds": 0,  # no stale cache while position open
}

# Paper auto-trade (simulated — no real money unless LIVE_ORDERS enabled)
PAPER_AUTO = {
    "only_strong_signals": True,   # legacy single-book: only take_trade
    "mode": "option",              # "option" = premium P&L; "fut" = BNF points
    "stop_loss_points": 40,        # used only in fut mode
    "stop_loss_premium_pct": 0.40, # option mode: exit if premium -40%
    "hold_minutes": 2,             # max hold if micro-exit does not fire
    "max_open_positions": 1,
}

# Live multi-capital paper books (direction entries, not take_trade-only)
PAPER_CAPITALS = {
    "enabled": True,
    "balances": [10000],
    "require_models_agree": True,
    "min_confidence": 0.60,
    "cash_deploy_frac": 0.80,      # max fraction of cash in premium
    "max_lots": 50,
    "stop_loss_premium_pct": 0.40,
    "take_profit_premium_pct": 0.30,
    "hold_minutes": 5,
    "cooldown_minutes": 3,
}

# Micro exit: banks + option premium bleed on WebSocket
MICRO_EXIT = {
    "enabled": True,
    "lookback_seconds": 15,
    "check_interval_seconds": 2,
    "min_banks_against": 8,
    "bnf_move_pct": 0.0003,
    "premium_drop_pct": 0.12,      # exit if option LTP drops 12% in lookback
    "theta_bleed_enabled": True,
    "theta_lookback_seconds": 90,
    "theta_bleed_pct": 0.08,       # slow bleed exit (risk control)
}

# Real Zerodha orders — OFF by default (paper only until you flip this)
LIVE_ORDERS = {
    "enabled": False,              # set True only when ready for real money
    "product": "MIS",              # intraday
    "order_type": "MARKET",
    "quantity_lots": 1,
    "tag": "BNFPRED",
}

# Walk-forward validation
WALK_FORWARD = {
    "train_months": 3,
    "test_months": 1,
    "min_train_rows": 5000,
    "purge_bars": 2,                # drop train rows whose label overlaps test
    "embargo_bars": 2,              # buffer after test (CPCV / non-contiguous)
    "use_purged_train": True,
    "run_cpcv": False,              # optional combinatorial purged CV (slow)
    "cpcv_n_groups": 6,
    "cpcv_n_test_groups": 2,
}

# Model hyperparameters (kept modest to reduce overfit)
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 100,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "verbose": -1,
    "n_estimators": 300,
    "random_state": 42,
}

LGBM_REGIME_PARAMS = {
    **{k: v for k, v in LGBM_PARAMS.items() if k not in ("objective", "metric")},
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
}

# Assumed independent trials for Deflated Sharpe (thresholds, features, gates,
# meta-label tweaks, TB params, etc. — honest count of iteration history).
DSR_TRIALS = {
    "n_trials": 80,           # conservative guess for this project's iteration history
    "sr_trials_var": None,    # None → use null Var(SR)≈1/(T-1); do not set 1.0
}

MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"

# Live 1-second CE/PE recorder (Kite WebSocket → parquet under data/kite/options/1s/)
OPTION_1S_RECORD = {
    "interval_seconds": 1,          # sample / bar size
    "max_expiries": 1,              # nearest expiry only; None = all listed
    "flush_seconds": 30,            # write parquet part every N seconds
    "forward_fill": True,           # carry last LTP when no tick in that second
    "ws_mode": "ltp",               # "ltp" | "quote" | "full" (full = depth+OI)
    "include_fut": True,            # also save BANKNIFTY FUT 1s bars
    "strike_band": None,            # None = full chain; or int ATM±N strikes (e.g. 30)
    "stop_at_close": True,          # exit after MARKET_CLOSE
}
