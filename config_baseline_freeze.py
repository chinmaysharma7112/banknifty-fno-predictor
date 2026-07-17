# Frozen baseline — do not tune against short samples.
# Created to lock the stack before long-history OOS validation.
# Re-run: python scripts/diagnose_oos.py --data data/kite/history_3y_1min.csv
# Do NOT change OPTION_MODEL / TRADING / WALK_FORWARD to chase DSR on new data.

BASELINE_ID = "2026-07-12-freeze-v1"
BASELINE_DATA_PRIMARY = "data/kite/history_3y_1min.csv"
BASELINE_DATA_FALLBACK = "data/kite/train_1min.csv"
# Clean 24m validation: ends 30d before train_1min iteration start (2026-05-12)
BASELINE_EVAL_MONTHS = 24
BASELINE_ITER_START = "2026-05-12"
BASELINE_LOOKBACK_BUFFER_DAYS = 30
BASELINE_WARMUP_DAYS = 45
BASELINE_CMD = (
    "python scripts/diagnose_oos.py "
    "--data data/kite/history_3y_1min.csv "
    "--eval-months 24 --iter-start 2026-05-12 "
    "--lookback-buffer-days 30 --warmup-days 45 "
    "--trials 80 --tag _24m_clean"
)

# Snapshot of knobs that define this baseline (mirrors config.py at freeze time)
OPTION_MODEL = {
    "use_premium_labels": True,
    "train_pe_model": True,
    "min_option_rows": 500,
    "strike_step": 100,
    "use_fee_aware_labels": True,
    "fee_edge_ret": 0.0008,
    "use_calibrated_probs": True,
    "calib_holdout_frac": 0.20,
    "use_black76_features": True,
    "use_vol_math": True,
    "use_risk_math": True,
    "atm_expiry_days": 14,
    "require_vol_edge": True,
    "require_entry_risk_ok": True,
    "require_hurst_fit": False,
    "train_vol_model": True,
    "use_hmm_regime": True,
    "use_meta_stacker": True,
    "use_meta_labeling": True,
    "meta_label_threshold": 0.55,
    "meta_label_min_rows": 400,
    "meta_label_shrink_k": 200,
    "loose_gates": False,
    "use_triple_barrier": True,
    "prefer_triple_barrier_label": True,
    "tb_max_bars": 2,
    "tb_pt_mult": 1.0,
    "tb_sl_mult": 1.0,
    "use_sample_uniqueness": True,
    "use_bank_pca": True,
    "bank_pca_components": 3,
    "bank_pca_window": 375,
    "drop_raw_bank_rets": False,
}

TRADING = {
    "confidence_threshold": 0.25,
    "min_bank_agreement": 8,
    "brokerage_per_trade": 20.0,
    "slippage_ticks": 1,
    "tick_size": 0.05,
    "lot_size": 15,
}

WALK_FORWARD = {
    "train_months": 3,
    "test_months": 1,
    "min_train_rows": 5000,
    "purge_bars": 2,
    "embargo_bars": 2,
    "use_purged_train": True,
    "run_cpcv": False,
    "cpcv_n_groups": 6,
    "cpcv_n_test_groups": 2,
}

FORWARD_BARS = 2

DSR_TRIALS = {
    "n_trials": 80,
    "sr_trials_var": None,
}

NOTES = """
Priority (do not reorder without new long-history DSR):
1. DONE — 24m clean baseline on frozen 2-min config → CONCLUSIVE NEGATIVE
   See output/diagnostics/NEGATIVE_RESULT_2min_baseline.md
2. Horizon sweep (15 / 60 / 375) on SAME harness — scripts/horizon_sweep.py
3. If horizon sweep also negative: order-flow/tick project (new data), not OHLC tweaks
4. FORBIDDEN: retune 2-min gates/features/meta to chase the old short-sample illusion
"""

NEGATIVE_RESULT_PATH = "output/diagnostics/NEGATIVE_RESULT_2min_baseline.md"
