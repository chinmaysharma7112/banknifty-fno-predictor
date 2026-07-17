"""Daily purged walk-forward + EOD backtest."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import DAILY_TRADING, DAILY_WALK_FORWARD, FORWARD_DAYS, TARGET_SYMBOL_DAILY
from src.deflated_sharpe import deflated_sharpe, dsr_sensitivity
from src.validation import sharpe_from_daily


def purge_daily_train(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    purge_days: int | None = None,
    embargo_days: int | None = None,
) -> pd.DataFrame:
    """Drop train dates whose label window overlaps the test period."""
    purge = int(purge_days if purge_days is not None else DAILY_WALK_FORWARD["purge_days"])
    embargo = int(
        embargo_days if embargo_days is not None else DAILY_WALK_FORWARD["embargo_days"]
    )
    if train_df.empty or test_df.empty:
        return train_df
    test_start = test_df.index.min()
    test_end = test_df.index.max()
    # Approximate trading-day deltas via calendar days * 1.5 buffer, but prefer
    # positional: drop last `purge` train rows before test_start and embargo after.
    train_idx = train_df.index.sort_values()
    # Keep dates strictly before test_start by at least purge trading rows
    # Find position of last train date < test_start
    before = train_idx[train_idx < test_start]
    if len(before) <= purge:
        kept_before = before[:0]
    else:
        kept_before = before[:-purge] if purge > 0 else before
    after = train_idx[train_idx > test_end]
    if embargo > 0 and len(after) > embargo:
        kept_after = after[embargo:]
    else:
        kept_after = after[:0]  # sequential WF: no after-test train
    keep = kept_before.append(kept_after)
    return train_df.loc[train_df.index.isin(keep)]


@dataclass
class DailyBacktestResult:
    summary: dict
    trades: pd.DataFrame
    daily: pd.DataFrame


def run_daily_backtest(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    forward_days: int | None = None,
) -> DailyBacktestResult:
    """
    EOD entries: signal on date t → enter at t close, exit at barrier or t+h close.
    Simplified: hold exactly forward_days using close-to-close signed return − costs.
    """
    h = int(forward_days if forward_days is not None else FORWARD_DAYS)
    tc = f"{TARGET_SYMBOL_DAILY}__close"
    work = df[[tc]].copy()
    if "label_up" in df.columns:
        work["label_up"] = df["label_up"]
    if "label_tb_up" in df.columns:
        work["label_tb_up"] = df["label_tb_up"]
    work = work.join(signals[["take_trade", "signal", "confidence"]], how="inner")
    work = work.rename(columns={tc: "close"})

    entries = work.loc[work["take_trade"] & (work["signal"] != 0)].copy()
    if entries.empty:
        return DailyBacktestResult(
            summary={"trades": 0, "win_rate": np.nan, "sharpe_daily": np.nan, "total_pnl": 0.0},
            trades=entries,
            daily=pd.DataFrame(),
        )

    exit_px = work["close"].shift(-h)
    entries["exit"] = exit_px.loc[entries.index]
    entries["gross_ret"] = (entries["exit"] - entries["close"]) / entries["close"] * entries["signal"]
    # Costs: ~Rs55 RT on options ≈ convert to index-return haircut via fee_floor
    from config import DAILY_BARRIER

    cost = float(DAILY_BARRIER["fee_floor_bnf"])
    entries["net_ret"] = entries["gross_ret"] - cost
    # PnL proxy: 1 lot options — scale net_ret * notional proxy (premium*lot ≈ 3000)
    prem_notional = 200.0 * DAILY_TRADING["lot_size"]
    entries["pnl_inr"] = entries["net_ret"] * prem_notional  # rough; direction P&L proxy

    if "label_tb_up" in entries.columns:
        entries["correct"] = (
            ((entries["signal"] == 1) & (entries["label_tb_up"] == 1))
            | ((entries["signal"] == -1) & (entries["label_tb_up"] == 0))
        )
    elif "label_up" in entries.columns:
        entries["correct"] = (
            ((entries["signal"] == 1) & (entries["label_up"] == 1))
            | ((entries["signal"] == -1) & (entries["label_up"] == 0))
        )
    else:
        entries["correct"] = entries["net_ret"] > 0

    daily = (
        entries.groupby(entries.index.normalize())
        .agg(trades=("signal", "count"), pnl_inr=("pnl_inr", "sum"), win=("correct", "mean"))
        .reset_index()
    )
    sharpe = sharpe_from_daily(daily["pnl_inr"]) if len(daily) >= 2 else float("nan")
    equity = entries["pnl_inr"].cumsum()
    dd = (equity - equity.cummax()).min() if len(equity) else 0.0

    summary = {
        "trades": int(len(entries)),
        "accuracy": float(entries["correct"].mean()),
        "win_rate": float((entries["net_ret"] > 0).mean()),
        "total_pnl": float(entries["pnl_inr"].sum()),
        "avg_pnl": float(entries["pnl_inr"].mean()),
        "max_drawdown": float(dd),
        "sharpe_daily": float(sharpe) if sharpe == sharpe else float("nan"),
        "avg_confidence": float(entries["confidence"].mean()),
        "forward_days": h,
    }
    return DailyBacktestResult(summary=summary, trades=entries, daily=daily)


def month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    months = pd.Series(index).dt.to_period("M").unique()
    return [p.start_time for p in sorted(months)]


def daily_regime_mask(df: pd.DataFrame) -> pd.Series:
    tradeable = set(["trend", "mean_revert"])
    if "regime_state" in df.columns:
        return df["regime_state"].isin(tradeable)
    return pd.Series(True, index=df.index)


def run_daily_walk_forward(
    featured: pd.DataFrame,
    feature_cols: list[str],
    forward_days: int,
    n_trials: int = 20,
) -> tuple[DailyBacktestResult, pd.DataFrame, dict]:
    from src.daily_models import generate_daily_signals, train_daily_models

    wf = DAILY_WALK_FORWARD
    months = month_starts(featured.index)
    train_m, test_m = wf["train_months"], wf["test_months"]
    min_train = wf["min_train_rows"]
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

    fold_rows = []
    oos_signals = []
    for train_start, train_end, test_start, test_end, label in splits:
        train_df = featured.loc[train_start:train_end]
        test_df = featured.loc[test_start:test_end]
        if wf.get("use_purged_train", True):
            train_df = purge_daily_train(
                train_df, test_df, purge_days=forward_days, embargo_days=forward_days
            )
        if len(train_df) < min_train or test_df.empty:
            continue
        try:
            bundle = train_daily_models(
                train_df, feature_cols, label_col="label_tb_up", forward_days=forward_days
            )
        except ValueError as exc:
            print(f"  [{label}] skip: {exc}")
            continue
        probs = bundle.predict_proba(test_df)
        sig = generate_daily_signals(probs, daily_regime_mask(test_df))
        bt = run_daily_backtest(test_df, sig, forward_days=forward_days)
        oos_signals.append(sig)
        fold_rows.append({"fold": label, **bt.summary})
        print(
            f"{label}: OOS trades={bt.summary.get('trades')} "
            f"win={bt.summary.get('win_rate')} sharpe={bt.summary.get('sharpe_daily')}"
        )

    folds = pd.DataFrame(fold_rows)
    if not oos_signals:
        empty = DailyBacktestResult(
            summary={"trades": 0}, trades=pd.DataFrame(), daily=pd.DataFrame()
        )
        return empty, folds, {}

    combined = pd.concat(oos_signals).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    overall = run_daily_backtest(featured, combined, forward_days=forward_days)
    daily_pnl = (
        overall.daily["pnl_inr"].to_numpy() if not overall.daily.empty else np.array([])
    )
    dsr = deflated_sharpe(daily_pnl, n_trials=n_trials)
    return overall, folds, {"dsr": dsr, "dsr_sensitivity": dsr_sensitivity(daily_pnl)}
