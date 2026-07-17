# Frozen daily/multi-day baseline — lock before any validation tuning.
# Standalone repo: banknifty-daily-predictor (split from banknifty-fno-predictor).

BASELINE_ID = "2026-07-12-daily-freeze-v1"
PARENT_NEGATIVE = "NEG-2026-07-12-2min-24m-clean"  # lives in sibling fno repo
FEE_MATH_REF = "output/diagnostics/DAILY_FEE_BARRIER_MATH.md"
SIBLING_INTRADAY_REPO = "../banknifty-fno-predictor"

FORWARD_DAYS = 2
DAILY_BARRIER = {
    "vol_ema_span": 20,
    "multiplier": 1.0,
    "fee_floor_bnf": 0.00021,
    "rt_cost_inr": 55.0,
}
DAILY_WALK_FORWARD = {
    "train_months": 24,
    "test_months": 3,
    "min_train_rows": 400,
    "purge_days": 2,
    "embargo_days": 2,
    "use_purged_train": True,
}
DAILY_EXECUTION = {
    "signal_start": "15:00",
    "signal_end": "15:25",
    "product": "NRML",
    "max_lots": 1,
}
DAILY_LGBM_PARAMS = {
    "learning_rate": 0.01,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 50,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 150,
}

NOTES = """
Track A (daily/multi-day) — retail-accessible data.
Does NOT reopen the frozen intraday OHLC stack (sibling banknifty-fno-predictor).
Sweep FORWARD_DAYS in {1,3,5} only after first freeze validation; do not retune LGBM/gates to chase DSR.
FII/DII + USDINR catalyst layer (2026-07-12): deferral LIFTED under lag-1 rules only
  (USDINR prior-session close; FII/DII ≤ t-1 published nets). Experiment tag: catalyst_v1.
  Do not retune LGBM/gates; compare Sharpe/DSR vs frozen OHLC-only daily baseline.
"""
