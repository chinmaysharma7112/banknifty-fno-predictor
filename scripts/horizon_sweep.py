"""
Horizon sweep on the SAME frozen 24m-clean harness as the negative 2-min result.

Does NOT retune gates/features/meta — only changes FORWARD_BARS (+ matching
tb_max_bars / purge / embargo). Archives each horizon's DSR beside the negative record.

Usage:
  python scripts/horizon_sweep.py
  python scripts/horizon_sweep.py --horizons 15,60,375
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import config


def _patch_horizon(bars: int) -> None:
    """Override horizon everywhere modules already bound FORWARD_BARS."""
    config.FORWARD_BARS = bars
    config.OPTION_MODEL["tb_max_bars"] = bars
    config.WALK_FORWARD["purge_bars"] = bars
    config.WALK_FORWARD["embargo_bars"] = bars

    # Re-bind imported copies in loaded modules (or load after patch)
    import src.features as features
    import src.backtest as backtest
    import src.models as models
    import src.triple_barrier as tb
    import src.purged_cv as purged
    import src.validation as validation
    import src.profit_math as profit

    for mod in (features, backtest, models, tb, purged, validation, profit):
        if hasattr(mod, "FORWARD_BARS"):
            mod.FORWARD_BARS = bars


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-harness horizon sweep")
    parser.add_argument("--horizons", default="15,60,375", help="Comma-separated FORWARD_BARS")
    parser.add_argument("--data", default="data/kite/history_3y_1min.csv")
    parser.add_argument("--eval-months", type=int, default=24)
    parser.add_argument("--iter-start", default="2026-05-12")
    parser.add_argument("--lookback-buffer-days", type=int, default=30)
    parser.add_argument("--warmup-days", type=int, default=45)
    parser.add_argument("--trials", type=int, default=80)
    args = parser.parse_args()

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    out_dir = Path("output/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    # Import diagnose helpers after we can patch; still patch before each run
    from scripts.diagnose_oos import _load_windowed_panel, _splits
    from src.backtest import run_backtest
    from src.deflated_sharpe import deflated_sharpe, dsr_sensitivity
    from src.features import feature_columns, training_label_column
    from src.models import generate_signals, train_models
    from src.pipeline import month_starts
    from src.purged_cv import apply_purge_to_train
    from src.regime_filter import apply_regime_filter
    from config import DSR_TRIALS, WALK_FORWARD

    for h in horizons:
        print("\n" + "=" * 60)
        print(f"HORIZON FORWARD_BARS={h}")
        print("=" * 60)
        _patch_horizon(h)

        # Features must be rebuilt at this horizon (labels depend on FORWARD_BARS)
        # Force re-import of add_features path with patched binding
        from src.features import add_features

        featured, win_meta = _load_windowed_panel(
            args.data,
            eval_months=args.eval_months,
            iter_start=args.iter_start,
            lookback_buffer_days=args.lookback_buffer_days,
            warmup_days=args.warmup_days,
        )
        # Re-run add_features is inside _load_windowed_panel — but it used
        # whatever FORWARD_BARS was at call time. We patched before call — OK
        # if features.FORWARD_BARS was patched. _load_windowed_panel calls
        # add_features which uses features.FORWARD_BARS — patched above.

        # Problem: _load_windowed_panel imports add_features at module level
        # in diagnose_oos with original binding. Re-patch diagnose_oos.FORWARD
        # by calling add_features ourselves instead.

        # Safer: rebuild panel here explicitly
        from src.data_loader import build_aligned_panel, load_fno_csv
        import pandas as pd

        iter_ts = pd.Timestamp(args.iter_start)
        panel_end = (iter_ts - pd.Timedelta(days=args.lookback_buffer_days)).normalize()
        panel_end = panel_end + pd.Timedelta(hours=23, minutes=59)
        eval_start = (panel_end - pd.DateOffset(months=args.eval_months)).normalize()
        warmup_start = (eval_start - pd.Timedelta(days=args.warmup_days)).normalize()

        raw = load_fno_csv(args.data)
        raw = raw[(raw["timestamp"] >= warmup_start) & (raw["timestamp"] <= panel_end)]
        featured = add_features(build_aligned_panel(raw))
        featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])
        featured = featured.loc[eval_start:panel_end]
        assert featured.index.max() < iter_ts

        feats = feature_columns(featured)
        months = month_starts(featured.index)
        min_train = (
            WALK_FORWARD["min_train_rows"]
            if len(months) > WALK_FORWARD["train_months"] + WALK_FORWARD["test_months"]
            else min(WALK_FORWARD["min_train_rows"], 800)
        )
        splits = _splits(featured)
        print(f"bars={len(featured):,} feats={len(feats)} folds={len(splits)} horizon={h}")

        rows = []
        oos_signals = []
        for train_start, train_end, test_start, test_end, label in splits:
            train_df = featured.loc[train_start:train_end]
            test_df = featured.loc[test_start:test_end]
            if WALK_FORWARD.get("use_purged_train", True) and not test_df.empty:
                train_df = apply_purge_to_train(
                    train_df, test_df, purge_bars=h, embargo_bars=h
                )
            if len(train_df) < min_train or test_df.empty:
                continue
            bundle = train_models(
                train_df, feats, label_col=training_label_column(train_df)
            )
            te_sig = generate_signals(
                bundle.predict_proba(test_df), apply_regime_filter(test_df)
            )
            te_bt = run_backtest(test_df, te_sig)
            oos_signals.append(te_sig)
            rows.append(
                {
                    "fold": label,
                    "horizon": h,
                    "oos_trades": te_bt.summary.get("trades", 0),
                    "oos_win": te_bt.summary.get("win_rate", float("nan")),
                    "oos_pnl": te_bt.summary.get("total_pnl", 0),
                    "oos_sharpe": te_bt.summary.get("sharpe_daily", float("nan")),
                }
            )
            print(
                f"  {label}: OOS n={rows[-1]['oos_trades']} "
                f"win={rows[-1]['oos_win']} sharpe={rows[-1]['oos_sharpe']}"
            )

        tag = f"_h{h}_24m_clean"
        folds = __import__("pandas").DataFrame(rows)
        folds.to_csv(out_dir / f"fold_is_oos{tag}.csv", index=False)

        if not oos_signals:
            print(f"No folds for horizon={h}")
            summary_rows.append({"horizon": h, "trades": 0, "dsr": float("nan")})
            continue

        combined = __import__("pandas").concat(oos_signals).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        overall = run_backtest(featured, combined)
        s = overall.summary
        daily = (
            overall.daily["pnl_inr"].to_numpy()
            if not overall.daily.empty
            else __import__("numpy").array([])
        )
        dsr = deflated_sharpe(
            daily, n_trials=args.trials, sr_trials_var=DSR_TRIALS.get("sr_trials_var")
        )
        overall.trades.to_csv(out_dir / f"oos_trades{tag}.csv")
        meta = {
            "horizon_bars": h,
            "horizon_minutes": h,
            "negative_baseline_ref": "NEG-2026-07-12-2min-24m-clean",
            "window": {
                "eval_start": str(eval_start.date()),
                "panel_end": str(panel_end),
                "iter_start": args.iter_start,
            },
            "summary": s,
            "dsr": dsr,
            "dsr_sensitivity": dsr_sensitivity(daily),
        }
        (out_dir / f"window_meta{tag}.json").write_text(
            json.dumps(meta, indent=2, default=str)
        )

        print(
            f"\nHORIZON {h}: trades={s.get('trades')} win={s.get('win_rate')} "
            f"sharpe={s.get('sharpe_daily')} pnl={s.get('total_pnl')} "
            f"DSR={dsr.get('dsr')} PSR0={dsr.get('psr_zero')} sig95={dsr.get('significant_95')}"
        )
        summary_rows.append(
            {
                "horizon": h,
                "trades": s.get("trades"),
                "win_rate": s.get("win_rate"),
                "sharpe_annual": dsr.get("sr_annual"),
                "pnl": s.get("total_pnl"),
                "max_dd": s.get("max_drawdown"),
                "psr_zero": dsr.get("psr_zero"),
                "dsr": dsr.get("dsr"),
                "significant_95": dsr.get("significant_95"),
                "T": dsr.get("n_obs"),
            }
        )

    summary = __import__("pandas").DataFrame(summary_rows)
    summary_path = out_dir / "horizon_sweep_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\n===== HORIZON SWEEP SUMMARY =====")
    print(summary.to_string(index=False))
    print(f"Wrote {summary_path}")

    # Restore 2-min so interactive sessions aren't left polluted
    _patch_horizon(2)


if __name__ == "__main__":
    main()
