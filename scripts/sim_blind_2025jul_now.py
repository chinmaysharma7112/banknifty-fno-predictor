"""
Blind year simulation: train ONLY on data before 2025-07-01, then replay
2025-07-01 → latest available with the frozen production model.

Capital: Rs 5,000 starting.
Instrument: Bank Nifty futures close proxy (same as diagnose_oos / backtest.py)
  — full-year CE/PE tapes are not in the repo; options would be *worse* costs
    on the same directional signal.

Rules:
- No training row with timestamp >= 2025-07-01
- Eval uses production generate_signals.take_trade only
- Equity starts at 5000; each accepted trade applies 1-lot futures net PnL
  (brokerage + tick slip). If cash cannot cover a notional floor, skip.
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

from config import DATA_DIR, FORWARD_BARS, TRADING
from src.backtest import run_backtest
from src.data_loader import build_aligned_panel
from src.deflated_sharpe import deflated_sharpe
from src.features import add_features, col, feature_columns, training_label_column
from src.models import generate_signals, train_models
from src.regime_filter import apply_regime_filter
from src.validation import sharpe_from_daily

TRAIN_END = "2025-07-01"  # exclusive — no peek on/after this instant
EVAL_START = "2025-07-01"
# Warmup before train for rolling features
WARMUP_START = "2024-12-01"


def load_slice(path: Path, start: str, end: str | None) -> pd.DataFrame:
    """Load kite long CSV filtered to [start, end)."""
    print(f"Loading {path.name} [{start} .. {end or 'eof'}) ...")
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else None
    chunks = []
    usecols = None
    for chunk in pd.read_csv(path, parse_dates=["timestamp"], chunksize=400_000):
        m = chunk["timestamp"] >= start_ts
        if end_ts is not None:
            m &= chunk["timestamp"] < end_ts
        part = chunk.loc[m]
        if len(part):
            chunks.append(part)
        # early stop if chunk is entirely past end
        if end_ts is not None and chunk["timestamp"].min() >= end_ts:
            break
    if not chunks:
        raise RuntimeError(f"No rows in {path} for window")
    raw = pd.concat(chunks, ignore_index=True)
    print(f"  raw rows={len(raw):,}  {raw.timestamp.min()} -> {raw.timestamp.max()}")
    return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=5000.0)
    ap.add_argument(
        "--data",
        default=str(DATA_DIR / "kite" / "history_max_1min.csv"),
    )
    ap.add_argument("--eval-end", default=None, help="exclusive end (default: data max)")
    args = ap.parse_args()

    data_path = Path(args.data)
    eval_end = args.eval_end  # None = through file

    print("=" * 72)
    print("BLIND SIM  train < 2025-07-01  |  eval 2025-07-01 -> now  |  capital Rs", args.capital)
    print("=" * 72)

    raw = load_slice(data_path, WARMUP_START, eval_end)
    panel = build_aligned_panel(raw)
    print("Building features...")
    feat = add_features(panel)
    feat = feat.dropna(subset=["ret_1m", "ret_5m"])
    feats = feature_columns(feat)
    label = training_label_column(feat)
    if label not in feat.columns:
        label = "label_edge_up" if "label_edge_up" in feat.columns else "label_up"

    cut = pd.Timestamp(TRAIN_END)
    train_df = feat.loc[feat.index < cut].copy()
    # Prefer recent train density: last ~6 calendar months before cut
    train_floor = cut - pd.DateOffset(months=6)
    train_df = train_df.loc[train_df.index >= train_floor]
    train_df = train_df.dropna(subset=[label])
    print(
        f"Train {train_df.index.min()} -> {train_df.index.max()}  "
        f"rows={len(train_df):,}  label={label}"
    )
    assert train_df.index.max() < cut, "TRAIN LEAK"

    print("\nTraining frozen production stack...")
    bundle = train_models(train_df, feats, label_col=label)

    eval_df = feat.loc[feat.index >= cut].copy()
    if eval_df.empty:
        raise SystemExit("No eval rows on/after 2025-07-01")
    print(f"Eval  {eval_df.index.min()} -> {eval_df.index.max()}  rows={len(eval_df):,}")

    for c in bundle.feature_cols:
        if c not in eval_df.columns:
            eval_df[c] = 0.0

    print("Predicting eval window...")
    # Chunk predict to limit memory
    probs_parts = []
    idx = eval_df.index
    step = 50_000
    for i in range(0, len(eval_df), step):
        sl = eval_df.iloc[i : i + step]
        probs_parts.append(bundle.predict_proba(sl[bundle.feature_cols]))
        print(f"  predict {min(i + step, len(eval_df)):,}/{len(eval_df):,}")
    probs = pd.concat(probs_parts)

    rmask = apply_regime_filter(eval_df)
    signals = generate_signals(probs, rmask)

    # Direction hit-rate on all bars
    tcol = col("BANKNIFTY_FUT", "close")
    fwd = eval_df[tcol].shift(-FORWARD_BARS)
    ret = (fwd - eval_df[tcol]) / eval_df[tcol]
    valid = ret.notna()
    pred_up = signals.loc[valid, "pred_up"].astype(int)
    actual_up = (ret.loc[valid] > 0).astype(int)
    hit = float((pred_up == actual_up).mean())
    n_take = int(signals["take_trade"].sum())
    print(f"\nDirection hit-rate : {hit:.1%}  (n={int(valid.sum())})")
    print(f"take_trade bars    : {n_take}")

    bt = run_backtest(eval_df, signals)
    print(
        f"Backtest trades    : {bt.summary.get('trades')}  "
        f"win={bt.summary.get('win_rate')}  "
        f"total_pnl_1lot={bt.summary.get('total_pnl')}"
    )

    # Capital path: apply trade PnLs in time order starting at Rs capital
    capital = float(args.capital)
    cash = capital
    equity_rows = []
    trades = bt.trades.copy() if bt.trades is not None else pd.DataFrame()
    min_cash = 900.0  # roughly 1 cheap option lot; skip if broke
    accepted = 0
    skipped = 0
    if len(trades):
        trades = trades.sort_index()
        for ts, row in trades.iterrows():
            pnl = float(row["pnl_inr"])
            if cash < min_cash:
                skipped += 1
                continue
            cash += pnl
            accepted += 1
            equity_rows.append(
                {
                    "timestamp": str(ts),
                    "pnl_inr": round(pnl, 2),
                    "cash": round(cash, 2),
                    "signal": int(row["signal"]),
                    "confidence": float(row.get("confidence", np.nan)),
                }
            )

    daily = bt.daily.copy() if bt.daily is not None and len(bt.daily) else pd.DataFrame()
    if len(daily) and "pnl_inr" in daily.columns:
        dsr = deflated_sharpe(daily["pnl_inr"].to_numpy(), n_trials=20)
        sharpe = sharpe_from_daily(daily["pnl_inr"])
    else:
        dsr = {"dsr": float("nan"), "psr": float("nan")}
        sharpe = float("nan")

    out = Path("output") / "sim" / "blind_2025jul_to_now"
    out.mkdir(parents=True, exist_ok=True)
    if equity_rows:
        pd.DataFrame(equity_rows).to_csv(out / "equity_trades.csv", index=False)
    if len(trades):
        trades.to_csv(out / "all_signal_trades.csv")

    pnl = cash - capital
    verdict = (
        "NO_TRADE"
        if accepted == 0
        else ("PROFIT" if pnl > 0 else "LOSS")
    )
    report = {
        "train_end_exclusive": TRAIN_END,
        "eval_start": str(eval_df.index.min()),
        "eval_end": str(eval_df.index.max()),
        "train_rows": int(len(train_df)),
        "eval_rows": int(len(eval_df)),
        "direction_hit_rate": hit,
        "take_trade_bars": n_take,
        "backtest_trades_1lot": int(bt.summary.get("trades") or 0),
        "backtest_win_rate": bt.summary.get("win_rate"),
        "backtest_total_pnl_1lot": bt.summary.get("total_pnl"),
        "starting_capital": capital,
        "ending_cash": round(cash, 2),
        "net_pnl": round(pnl, 2),
        "pnl_pct": round(100.0 * pnl / capital, 2),
        "trades_applied": accepted,
        "trades_skipped_low_cash": skipped,
        "sharpe_daily_1lot_stream": sharpe,
        "dsr_approx": dsr.get("dsr") if isinstance(dsr, dict) else dsr,
        "psr_approx": dsr.get("psr") if isinstance(dsr, dict) else None,
        "verdict": verdict,
        "instrument_note": (
            "BANKNIFTY_FUT close proxy (Rs20 + tick). Not CE/PE premium. "
            "Rs5k cannot margin real BNF futures; this is research P&L on model orders."
        ),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    lines = [
        "=" * 72,
        "BLIND SIM REPORT — Jul 2025 → now | train < 2025-07-01 | Rs 5,000",
        "=" * 72,
        f"Train leak check     : PASS (max train ts < {TRAIN_END})",
        f"Eval window          : {report['eval_start']} → {report['eval_end']}",
        f"Direction hit-rate   : {hit:.1%}",
        f"Model take_trade bars: {n_take}",
        f"1-lot fut backtest   : trades={report['backtest_trades_1lot']}  "
        f"win={report['backtest_win_rate']}  pnl={report['backtest_total_pnl_1lot']}",
        "",
        f"Start capital        : Rs {capital:,.2f}",
        f"End cash             : Rs {cash:,.2f}",
        f"Net P&L              : Rs {pnl:+,.2f} ({report['pnl_pct']:+.1f}%)",
        f"Trades applied       : {accepted}  (skipped low-cash={skipped})",
        f"Sharpe (daily, 1lot) : {sharpe}",
        f"DSR (N=20 approx)    : {report['dsr_approx']}",
        "",
        f"VERDICT              : {verdict}",
        "",
        "NOTE: Futures-cost proxy on production take_trade only.",
        "No Jul-2025+ data used in training. Full-year option tapes not available.",
        f"Artifacts: {out}",
        "=" * 72,
    ]
    txt = "\n".join(lines)
    (out / "REPORT.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


if __name__ == "__main__":
    main()
