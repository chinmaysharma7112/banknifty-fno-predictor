"""Walk-forward backtest with costs for 80% mode signals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import FORWARD_BARS, TARGET_SYMBOL, TRADING
from src.features import col
from src.validation import naive_baseline_accuracy, sharpe_from_daily


@dataclass
class BacktestResult:
    summary: dict
    trades: pd.DataFrame
    daily: pd.DataFrame


def run_backtest(
    df: pd.DataFrame,
    signals: pd.DataFrame,
) -> BacktestResult:
    """Evaluate selected trades with simple fixed-hold PnL."""
    close_col = col(TARGET_SYMBOL, "close")
    work = df[[close_col, "label_up"]].copy()
    if "ret_1m" in df.columns:
        work["ret_1m"] = df["ret_1m"]
    work = work.join(signals[["take_trade", "signal", "confidence"]], how="inner")
    work = work.rename(columns={close_col: "close"})

    # Naive baselines on full aligned window (not only selected trades)
    baseline = naive_baseline_accuracy(work, label_col="label_up")

    entry_mask = work["take_trade"] & (work["signal"] != 0)
    trades = work.loc[entry_mask].copy()
    if trades.empty:
        return BacktestResult(
            summary={
                "trades": 0,
                "accuracy": np.nan,
                "trades_per_day": 0.0,
                "win_rate": np.nan,
                "avg_pnl": 0.0,
                "total_pnl": 0.0,
                "max_drawdown": 0.0,
                "sharpe_daily": np.nan,
                "edge_vs_persistence": np.nan,
                **baseline,
            },
            trades=trades,
            daily=pd.DataFrame(),
        )

    # Realized direction over 2-minute horizon
    trades["actual_up"] = work.loc[trades.index, "label_up"]
    trades["pred_up"] = (trades["signal"] == 1).astype(int)
    trades["correct"] = trades["pred_up"] == trades["actual_up"]

    # PnL: long if signal=1, short if signal=-1
    exit_close = work["close"].shift(-FORWARD_BARS)
    entry_close = trades["close"]
    exit_at_trade = exit_close.loc[trades.index]
    raw_points = (exit_at_trade - entry_close) / entry_close
    signed_ret = raw_points * trades["signal"]
    trades["gross_ret"] = signed_ret

    slippage = TRADING["slippage_ticks"] * TRADING["tick_size"]
    cost_points = (TRADING["brokerage_per_trade"] / TRADING["lot_size"]) / entry_close
    slip_points = (2 * slippage) / entry_close  # entry + exit
    trades["net_ret"] = trades["gross_ret"] - cost_points - slip_points
    trades["pnl_inr"] = trades["net_ret"] * entry_close * TRADING["lot_size"]

    accuracy = trades["correct"].mean()
    win_rate = (trades["net_ret"] > 0).mean()
    total_pnl = trades["pnl_inr"].sum()
    avg_pnl = trades["pnl_inr"].mean()

    daily = (
        trades.groupby(trades.index.date)
        .agg(
            trades=("signal", "count"),
            accuracy=("correct", "mean"),
            pnl_inr=("pnl_inr", "sum"),
        )
        .reset_index(names="date")
    )

    equity = trades["pnl_inr"].cumsum()
    drawdown = equity - equity.cummax()
    max_dd = drawdown.min() if not drawdown.empty else 0.0

    # DD decomposition: concentrated (few bad trades) vs diffuse (signal problem)
    dd_stats = _decompose_drawdown(trades["pnl_inr"], drawdown, max_dd)

    n_days = max((trades.index.max() - trades.index.min()).days, 1)
    trades_per_day = len(trades) / n_days
    sharpe = sharpe_from_daily(daily["pnl_inr"]) if not daily.empty else float("nan")

    persist = baseline.get("persistence_acc", float("nan"))
    edge_vs_persist = (
        float(accuracy - persist) if persist == persist else float("nan")
    )

    summary = {
        "trades": int(len(trades)),
        "accuracy": float(accuracy),
        "trades_per_day": float(trades_per_day),
        "win_rate": float(win_rate),
        "avg_pnl": float(avg_pnl),
        "total_pnl": float(total_pnl),
        "max_drawdown": float(max_dd),
        "avg_confidence": float(trades["confidence"].mean()),
        "sharpe_daily": float(sharpe) if sharpe == sharpe else float("nan"),
        "edge_vs_persistence": edge_vs_persist,
        **dd_stats,
        **baseline,
    }

    return BacktestResult(summary=summary, trades=trades, daily=daily)


def _decompose_drawdown(
    pnl: pd.Series, drawdown: pd.Series, max_dd: float
) -> dict:
    """
    Is max DD one/two disasters (sizing) or many mediocre losses (signal)?
    """
    empty = {
        "dd_worst_trade_pnl": 0.0,
        "dd_worst_trade_frac": 0.0,
        "dd_top3_losers_frac": 0.0,
        "dd_n_trades_in_trough": 0,
        "dd_diagnosis": "n/a",
    }
    if pnl.empty or not np.isfinite(max_dd) or max_dd >= 0:
        return empty

    losers = pnl[pnl < 0].sort_values()
    worst = float(losers.iloc[0]) if len(losers) else 0.0
    top3 = float(losers.iloc[:3].sum()) if len(losers) else 0.0
    abs_dd = abs(float(max_dd))
    worst_frac = abs(worst) / abs_dd if abs_dd > 0 else 0.0
    top3_frac = abs(top3) / abs_dd if abs_dd > 0 else 0.0

    # Trades from peak equity to trough
    trough_i = int(drawdown.values.argmin())
    peak_i = int(pnl.iloc[: trough_i + 1].cumsum().values.argmax()) if trough_i >= 0 else 0
    n_in_trough = max(trough_i - peak_i + 1, 0)

    if worst_frac >= 0.50:
        diagnosis = "concentrated"  # sizing / stop problem
    elif top3_frac >= 0.70:
        diagnosis = "semi_concentrated"
    else:
        diagnosis = "diffuse"  # signal problem

    return {
        "dd_worst_trade_pnl": worst,
        "dd_worst_trade_frac": float(worst_frac),
        "dd_top3_losers_frac": float(top3_frac),
        "dd_n_trades_in_trough": int(n_in_trough),
        "dd_diagnosis": diagnosis,
    }
