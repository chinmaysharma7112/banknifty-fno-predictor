"""
OOS diagnostics: Deflated Sharpe, DD decomposition, IS trades vs win-rate.

Supports a clean long-history window that excludes an iteration slice with
lookback buffer (so rolling features cannot touch excluded bars).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore")

from config import DSR_TRIALS, WALK_FORWARD
from src.backtest import run_backtest
from src.data_loader import build_aligned_panel, load_fno_csv
from src.deflated_sharpe import deflated_sharpe, dsr_sensitivity
from src.features import add_features, feature_columns, training_label_column
from src.models import generate_signals, train_models
from src.pipeline import day_starts, month_starts
from src.purged_cv import apply_purge_to_train
from src.regime_filter import apply_regime_filter

# train_1min iteration window (do not validate on / bleed into this)
DEFAULT_ITER_START = "2026-05-12"
# Longest causal lookbacks: india_vix_z ~20 trading days, bank_pca=375 bars (~1 session),
# hurst/vol ≤64/60 bars. 30 calendar days is a conservative buffer past 20 sessions.
DEFAULT_LOOKBACK_BUFFER_DAYS = 30
DEFAULT_WARMUP_DAYS = 45  # extra history before eval start for feature warm-up only


def _splits(featured: pd.DataFrame):
    months = month_starts(featured.index)
    days = day_starts(featured.index)
    train_m = WALK_FORWARD["train_months"]
    test_m = WALK_FORWARD["test_months"]
    splits = []
    if len(months) > train_m + test_m:
        for i in range(train_m, len(months) - test_m + 1):
            train_start = months[i - train_m]
            train_end = months[i] - pd.Timedelta(seconds=1)
            test_start = months[i]
            test_end = months[min(i + test_m, len(months)) - 1] + pd.offsets.MonthEnd(0)
            splits.append(
                (train_start, train_end, test_start, test_end, str(test_start.to_period("M")))
            )
    else:
        for i in range(3, len(days)):
            train_start = days[i - 3]
            train_end = days[i - 1] + pd.Timedelta(hours=23, minutes=59)
            test_start = days[i]
            test_end = test_start + pd.Timedelta(hours=23, minutes=59)
            splits.append(
                (train_start, train_end, test_start, test_end, str(test_start.date()))
            )
    return splits


def _load_windowed_panel(
    data_path: str,
    eval_months: int,
    iter_start: str,
    lookback_buffer_days: int,
    warmup_days: int,
) -> tuple[pd.DataFrame, dict]:
    """
    Build features on [warmup_start, panel_end], then keep only [eval_start, panel_end].

    panel_end = iter_start - lookback_buffer  (exclusive of iteration + buffer)
    eval_start = panel_end - eval_months
    warmup_start = eval_start - warmup_days  (for rolling feature burn-in only)
    """
    iter_ts = pd.Timestamp(iter_start)
    panel_end = iter_ts - pd.Timedelta(days=lookback_buffer_days)
    panel_end = panel_end.normalize() + pd.Timedelta(hours=23, minutes=59)
    eval_start = (panel_end - pd.DateOffset(months=eval_months)).normalize()
    warmup_start = (eval_start - pd.Timedelta(days=warmup_days)).normalize()

    print("Window plan (excludes iteration + lookback buffer):")
    print(f"  iteration_start     : {iter_ts.date()} (excluded)")
    print(f"  lookback_buffer_days: {lookback_buffer_days}")
    print(f"  panel_end           : {panel_end}")
    print(f"  eval_start          : {eval_start.date()}  ({eval_months}m window)")
    print(f"  warmup_start        : {warmup_start.date()} (dropped after features)")

    raw = load_fno_csv(data_path)
    if "timestamp" in raw.columns:
        raw = raw[(raw["timestamp"] >= warmup_start) & (raw["timestamp"] <= panel_end)]
    print(f"  raw rows in warmup..panel_end: {len(raw):,}")

    panel = build_aligned_panel(raw)
    featured = add_features(panel)
    featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])

    featured = featured.loc[eval_start:panel_end]
    meta = {
        "iter_start": str(iter_ts.date()),
        "panel_end": str(panel_end),
        "eval_start": str(eval_start.date()),
        "warmup_start": str(warmup_start.date()),
        "lookback_buffer_days": lookback_buffer_days,
        "eval_months": eval_months,
        "max_ts": str(featured.index.max()) if len(featured) else None,
        "min_ts": str(featured.index.min()) if len(featured) else None,
    }
    assert featured.empty or featured.index.max() < iter_ts, (
        "Feature panel reaches into iteration slice — abort"
    )
    assert featured.empty or featured.index.max() <= panel_end, (
        "Feature panel exceeds panel_end — abort"
    )
    print(f"  eval bars: {len(featured):,}  [{meta['min_ts']} -> {meta['max_ts']}]")
    return featured, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="DSR + DD + late-fold diagnostics")
    parser.add_argument("--data", default="data/kite/train_1min.csv")
    parser.add_argument("--trials", type=int, default=DSR_TRIALS["n_trials"])
    parser.add_argument(
        "--eval-months",
        type=int,
        default=0,
        help="If >0, use last N months ending before iteration slice (with lookback buffer)",
    )
    parser.add_argument("--iter-start", default=DEFAULT_ITER_START)
    parser.add_argument("--lookback-buffer-days", type=int, default=DEFAULT_LOOKBACK_BUFFER_DAYS)
    parser.add_argument("--warmup-days", type=int, default=DEFAULT_WARMUP_DAYS)
    parser.add_argument("--tag", default="", help="Suffix for output files")
    args = parser.parse_args()

    if args.eval_months > 0:
        featured, win_meta = _load_windowed_panel(
            args.data,
            eval_months=args.eval_months,
            iter_start=args.iter_start,
            lookback_buffer_days=args.lookback_buffer_days,
            warmup_days=args.warmup_days,
        )
    else:
        print(f"Loading {args.data} (full file)")
        featured = add_features(build_aligned_panel(load_fno_csv(args.data)))
        featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])
        win_meta = {}

    feats = feature_columns(featured)
    months = month_starts(featured.index)
    min_train = (
        WALK_FORWARD["min_train_rows"]
        if len(months) > WALK_FORWARD["train_months"] + WALK_FORWARD["test_months"]
        else min(WALK_FORWARD["min_train_rows"], 800)
    )
    splits = _splits(featured)
    print(f"bars={len(featured):,} feats={len(feats)} folds={len(splits)} min_train={min_train}")

    rows = []
    oos_signals = []
    for train_start, train_end, test_start, test_end, label in splits:
        train_df = featured.loc[train_start:train_end]
        test_df = featured.loc[test_start:test_end]
        if WALK_FORWARD.get("use_purged_train", True) and not test_df.empty:
            train_df = apply_purge_to_train(train_df, test_df)
        if len(train_df) < min_train or test_df.empty:
            continue
        bundle = train_models(train_df, feats, label_col=training_label_column(train_df))
        tr_bt = run_backtest(
            train_df,
            generate_signals(bundle.predict_proba(train_df), apply_regime_filter(train_df)),
        )
        te_sig = generate_signals(
            bundle.predict_proba(test_df), apply_regime_filter(test_df)
        )
        te_bt = run_backtest(test_df, te_sig)
        oos_signals.append(te_sig)
        rows.append(
            {
                "fold": label,
                "meta_n": bundle.meta_label_n_fit,
                "is_trades": tr_bt.summary.get("trades", 0),
                "is_win": tr_bt.summary.get("win_rate", np.nan),
                "oos_trades": te_bt.summary.get("trades", 0),
                "oos_win": te_bt.summary.get("win_rate", np.nan),
                "oos_pnl": te_bt.summary.get("total_pnl", 0),
            }
        )
        print(
            f"{label}: meta_n={bundle.meta_label_n_fit} "
            f"IS n={rows[-1]['is_trades']} win={rows[-1]['is_win']} "
            f"OOS n={rows[-1]['oos_trades']} win={rows[-1]['oos_win']}"
        )

    folds = pd.DataFrame(rows)
    if not oos_signals:
        print("No folds completed — aborting summary")
        return

    combined = pd.concat(oos_signals).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    overall = run_backtest(featured, combined)
    s = overall.summary
    daily_pnl = overall.daily["pnl_inr"].to_numpy() if not overall.daily.empty else np.array([])

    print("\n===== COMBINED OOS =====")
    print(
        f"trades={s['trades']} win={s.get('win_rate', float('nan')):.2%} "
        f"sharpe={s.get('sharpe_daily', float('nan')):.2f} "
        f"pnl={s.get('total_pnl', 0):.0f} dd={s.get('max_drawdown', 0):.0f}"
    )
    print(
        f"DD diagnosis={s.get('dd_diagnosis')} "
        f"worst_trade={s.get('dd_worst_trade_pnl', 0):.0f} "
        f"({s.get('dd_worst_trade_frac', 0):.0%} of DD) "
        f"top3={s.get('dd_top3_losers_frac', 0):.0%} of DD "
        f"trades_in_trough={s.get('dd_n_trades_in_trough', 0)}"
    )

    print("\n===== DEFLATED SHARPE =====")
    dsr = deflated_sharpe(
        daily_pnl,
        n_trials=args.trials,
        sr_trials_var=DSR_TRIALS.get("sr_trials_var"),
    )
    print(
        f"SR_ann={dsr['sr_annual']:.2f}  SR0(N={dsr['n_trials']})={dsr['sr0']:.3f}  "
        f"PSR(0)={dsr['psr_zero']:.3f}  DSR={dsr['dsr']:.3f}  "
        f"sig@95%={dsr['significant_95']}  T={dsr['n_obs']}  "
        f"skew={dsr['skew']:.2f} kurt={dsr['kurtosis']:.2f}"
    )
    print("DSR vs assumed trial count:")
    for row in dsr_sensitivity(daily_pnl):
        flag = " <--" if row["n_trials"] == args.trials else ""
        print(
            f"  N={row['n_trials']:>4}: DSR={row['dsr']:.3f}  "
            f"SR0={row['sr0']:.3f}  sig95={row['significant_95']}{flag}"
        )

    print("\n===== IS TRADES vs WIN RATE (smoking gun check) =====")
    is_f = folds[folds["is_trades"] > 0].copy()
    if len(is_f) >= 3:
        corr = is_f["is_trades"].corr(is_f["is_win"])
        print(f"corr(IS trades, IS win) = {corr:.3f}  (negative => small-n lucky subsets)")
        is_f["bin"] = pd.qcut(is_f["is_trades"], q=min(3, len(is_f)), duplicates="drop")
        print(
            is_f.groupby("bin", observed=True).agg(
                folds=("fold", "count"),
                avg_trades=("is_trades", "mean"),
                avg_win=("is_win", "mean"),
            )
        )
    else:
        print("Not enough IS-trading folds for correlation")

    out = Path("output/diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"_{args.eval_months}m" if args.eval_months else "")
    folds_path = out / f"fold_is_oos{tag}.csv"
    trades_path = out / f"oos_trades{tag}.csv"
    meta_path = out / f"window_meta{tag}.json"
    folds.to_csv(folds_path, index=False)
    overall.trades.to_csv(trades_path)
    if win_meta:
        meta_path.write_text(json.dumps({**win_meta, "dsr": dsr}, indent=2, default=str))
    print(f"\nWrote {folds_path} and {trades_path}")


if __name__ == "__main__":
    main()
