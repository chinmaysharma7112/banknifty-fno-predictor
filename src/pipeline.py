"""End-to-end walk-forward pipeline with purge/embargo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import WALK_FORWARD
from src.backtest import BacktestResult, run_backtest
from src.data_loader import build_aligned_panel, load_fno_csv
from src.features import add_features, feature_columns, training_label_column
from src.models import generate_signals, train_models
from src.purged_cv import apply_purge_to_train, combinatorial_purged_folds, importance_stability
from src.regime_filter import apply_regime_filter
from src.validation import audit_lookahead


def month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    months = pd.Series(index).dt.to_period("M").unique()
    return [p.start_time for p in sorted(months)]


def day_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    days = pd.Series(index).dt.normalize().unique()
    return sorted(days)


def _run_folds(
    featured: pd.DataFrame,
    feats: list[str],
    confidence: float | None,
    splits: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, str]],
    min_train_rows: int,
) -> tuple[list[pd.DataFrame], list[dict], list[pd.Series]]:
    all_signals: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    importances: list[pd.Series] = []
    use_purge = WALK_FORWARD.get("use_purged_train", True)

    for train_start, train_end, test_start, test_end, label in splits:
        train_df = featured.loc[train_start:train_end]
        test_df = featured.loc[test_start:test_end]

        if use_purge and not test_df.empty:
            before = len(train_df)
            train_df = apply_purge_to_train(train_df, test_df)
            purged = before - len(train_df)
            if purged:
                print(f"  [{label}] purged {purged:,} overlapping train rows")

        if len(train_df) < min_train_rows or test_df.empty:
            continue

        label_col = training_label_column(train_df)
        bundle = train_models(train_df, feats, label_col=label_col)
        probs = bundle.predict_proba(test_df)
        regime_mask = apply_regime_filter(test_df)
        signals = generate_signals(probs, regime_mask, confidence=confidence)
        all_signals.append(signals)

        fold_result = run_backtest(test_df, signals)
        fold_rows.append({"test_month": label, **fold_result.summary})

        # Fold feature importance (LGBM gain)
        try:
            imp = pd.Series(
                bundle.lgbm_direction.feature_importances_,
                index=bundle.feature_cols,
                name=label,
            )
            importances.append(imp)
        except Exception:
            pass

    return all_signals, fold_rows, importances


def walk_forward(
    data_path: str | Path,
    confidence: float | None = None,
) -> tuple[BacktestResult, pd.DataFrame]:
    """
    Run rolling walk-forward with purge/embargo on train labels that
    overlap the test window (overlapping FORWARD_BARS labels are not IID).
    """
    raw = load_fno_csv(data_path)
    panel = build_aligned_panel(raw)
    featured = add_features(panel)
    featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])

    feats = feature_columns(featured)
    audit = audit_lookahead(featured, feats)
    if not audit["ok"]:
        print(
            "WARNING lookahead audit failed: "
            f"leaked={audit['leaked_label_cols']} "
            f"suspicious={audit['suspicious_future_corr']}"
        )
    else:
        print(f"Lookahead audit OK ({audit['n_features']} features)")

    months = month_starts(featured.index)
    days = day_starts(featured.index)
    train_m = WALK_FORWARD["train_months"]
    test_m = WALK_FORWARD["test_months"]
    min_train_rows = WALK_FORWARD["min_train_rows"]

    splits: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, str]] = []

    if len(months) > train_m + test_m:
        for i in range(train_m, len(months) - test_m + 1):
            train_start = months[i - train_m]
            train_end = months[i] - pd.Timedelta(seconds=1)
            test_start = months[i]
            test_end = months[min(i + test_m, len(months)) - 1] + pd.offsets.MonthEnd(0)
            splits.append(
                (train_start, train_end, test_start, test_end, str(test_start.to_period("M")))
            )
    elif len(days) >= 5:
        min_train_rows = min(min_train_rows, 800)
        for i in range(3, len(days)):
            train_start = days[i - 3]
            train_end = days[i - 1] + pd.Timedelta(hours=23, minutes=59)
            test_start = days[i]
            test_end = test_start + pd.Timedelta(hours=23, minutes=59)
            splits.append(
                (train_start, train_end, test_start, test_end, str(test_start.date()))
            )

    all_signals, fold_rows, importances = _run_folds(
        featured, feats, confidence, splits, min_train_rows
    )

    if importances:
        stab = importance_stability(importances)
        if not stab.empty:
            unstable = stab[stab["cv"] > 1.5].head(10)
            if len(unstable):
                print(
                    "Unstable features (high CV across folds — consider pruning): "
                    + ", ".join(unstable.index.astype(str).tolist())
                )

    if not all_signals:
        empty = BacktestResult(
            summary={
                "trades": 0,
                "accuracy": float("nan"),
                "trades_per_day": 0.0,
                "lookahead_ok": audit["ok"],
            },
            trades=pd.DataFrame(),
            daily=pd.DataFrame(),
        )
        return empty, pd.DataFrame()

    combined_signals = pd.concat(all_signals).sort_index()
    combined_signals = combined_signals[~combined_signals.index.duplicated(keep="last")]

    result = run_backtest(featured, combined_signals)
    result.summary["lookahead_ok"] = audit["ok"]
    result.summary["n_features"] = audit["n_features"]
    folds = pd.DataFrame(fold_rows)

    # Optional CPCV Sharpe distribution (expensive)
    if WALK_FORWARD.get("run_cpcv", False):
        cpcv_sharpes = _run_cpcv(featured, feats, confidence, min_train_rows)
        if cpcv_sharpes:
            result.summary["cpcv_sharpe_mean"] = float(np.nanmean(cpcv_sharpes))
            result.summary["cpcv_sharpe_p05"] = float(np.nanpercentile(cpcv_sharpes, 5))
            result.summary["cpcv_sharpe_p95"] = float(np.nanpercentile(cpcv_sharpes, 95))
            result.summary["cpcv_n_paths"] = len(cpcv_sharpes)
            print(
                f"CPCV Sharpe distribution: mean={result.summary['cpcv_sharpe_mean']:.2f} "
                f"p05={result.summary['cpcv_sharpe_p05']:.2f} "
                f"p95={result.summary['cpcv_sharpe_p95']:.2f} "
                f"(n={len(cpcv_sharpes)})"
            )

    return result, folds


def _run_cpcv(
    featured: pd.DataFrame,
    feats: list[str],
    confidence: float | None,
    min_train_rows: int,
) -> list[float]:
    sharpes: list[float] = []
    n_groups = int(WALK_FORWARD.get("cpcv_n_groups", 6))
    n_test = int(WALK_FORWARD.get("cpcv_n_test_groups", 2))
    for train_idx, test_idx, label in combinatorial_purged_folds(
        featured.index, n_groups=n_groups, n_test_groups=n_test
    ):
        train_df = featured.loc[train_idx]
        test_df = featured.loc[test_idx]
        if len(train_df) < min_train_rows:
            continue
        label_col = training_label_column(train_df)
        bundle = train_models(train_df, feats, label_col=label_col)
        probs = bundle.predict_proba(test_df)
        signals = generate_signals(probs, apply_regime_filter(test_df), confidence=confidence)
        fold_result = run_backtest(test_df, signals)
        sharpes.append(fold_result.summary.get("sharpe_daily", float("nan")))
        print(f"  CPCV {label}: sharpe={sharpes[-1]:.2f} trades={fold_result.summary.get('trades', 0)}")
    return sharpes


def format_report(result: BacktestResult, folds: pd.DataFrame) -> str:
    s = result.summary
    lines = [
        "=" * 60,
        "BANKNIFTY FNO — PURGED WALK-FORWARD REPORT",
        "=" * 60,
        f"Selected trades      : {s.get('trades', 0)}",
        f"Directional accuracy : {s.get('accuracy', float('nan')):.2%}" if s.get("trades") else "Directional accuracy : n/a",
        f"Trades per day       : {s.get('trades_per_day', 0):.2f}",
        f"Win rate (after cost): {s.get('win_rate', float('nan')):.2%}" if s.get("trades") else "Win rate (after cost): n/a",
        f"Avg PnL per trade    : {s.get('avg_pnl', 0):.2f} INR",
        f"Total PnL            : {s.get('total_pnl', 0):.2f} INR",
        f"Max drawdown         : {s.get('max_drawdown', 0):.2f} INR",
        f"Daily Sharpe         : {s.get('sharpe_daily', float('nan')):.2f}" if s.get("trades") else "Daily Sharpe         : n/a",
        f"Avg confidence       : {s.get('avg_confidence', float('nan')):.2%}" if s.get("trades") else "Avg confidence       : n/a",
        "",
        "Naive baselines (same window):",
        f"  Persistence (sign ret_1m): {s.get('persistence_acc', float('nan')):.2%}",
        f"  Always-up / base rate    : {s.get('always_up_acc', float('nan')):.2%}",
        f"  Majority class           : {s.get('majority_acc', float('nan')):.2%}",
        f"  Model edge vs persistence: {s.get('edge_vs_persistence', float('nan')):+.2%}" if s.get("trades") else "  Model edge vs persistence: n/a",
        f"Lookahead audit      : {'OK' if s.get('lookahead_ok', True) else 'FAILED'}",
    ]
    if s.get("cpcv_n_paths"):
        lines += [
            "",
            "CPCV Sharpe distribution:",
            f"  mean={s.get('cpcv_sharpe_mean', float('nan')):.2f}  "
            f"p05={s.get('cpcv_sharpe_p05', float('nan')):.2f}  "
            f"p95={s.get('cpcv_sharpe_p95', float('nan')):.2f}  "
            f"(n={s.get('cpcv_n_paths')})",
        ]
    lines += ["", "OOS fold summary:"]
    if folds.empty:
        lines.append("  (no folds completed — need more data)")
    else:
        for _, row in folds.iterrows():
            acc = row.get("accuracy", float("nan"))
            sharpe = row.get("sharpe_daily", float("nan"))
            edge = row.get("edge_vs_persistence", float("nan"))
            lines.append(
                f"  {row['test_month']}: trades={int(row['trades'])}, "
                f"acc={acc:.1%}, sharpe={sharpe:.2f}, "
                f"edge_vs_naive={edge:+.1%}, pnl={row.get('total_pnl', 0):.0f} INR"
            )
    lines.append("=" * 60)
    return "\n".join(lines)
