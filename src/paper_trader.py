"""Paper-trade log: score each signal 2 minutes later (no real orders)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pandas as pd

from config import FORWARD_BARS
from src.live_predict import LiveSignal

PAPER_DIR = Path("output") / "live"
PAPER_LOG = PAPER_DIR / "paper_trades.csv"
PAPER_SUMMARY = PAPER_DIR / "paper_summary.txt"


@dataclass
class _Pending:
    bar_time: pd.Timestamp
    entry_price: float
    pred_up: int
    lean_action: str
    confidence: float
    strength: str
    data_source: str


_pending: list[_Pending] = []
_logged_keys: set[str] = set()


def _header() -> str:
    return (
        "signal_time,resolved_at,action,confidence,strength,entry_price,exit_price,"
        "move_pts,actual_direction,pred_correct,data_source\n"
    )


def queue_signal(signal: LiveSignal) -> None:
    """Register a signal bar for 2-minute outcome check."""
    key = f"{signal.bar_time_ist}_{signal.lean_action}"
    if key in _logged_keys:
        return
    _pending.append(
        _Pending(
            bar_time=pd.Timestamp(signal.timestamp),
            entry_price=signal.banknifty_close,
            pred_up=signal.pred_up,
            lean_action=signal.lean_action,
            confidence=signal.confidence,
            strength=signal.strength,
            data_source=signal.data_source,
        )
    )


def resolve_paper_trades(
    current_price: float,
    now: pd.Timestamp | None = None,
) -> list[dict]:
    """
    Close pending signals once FORWARD_BARS minutes have passed.
    Returns list of resolved trade dicts from this call.
    """
    now = now or pd.Timestamp.now().tz_localize(None)
    horizon = timedelta(minutes=FORWARD_BARS)
    resolved: list[dict] = []

    still_open: list[_Pending] = []
    for item in _pending:
        if now < item.bar_time + horizon:
            still_open.append(item)
            continue

        move = current_price - item.entry_price
        actual_up = move > 0
        pred_correct = (item.pred_up == 1) == actual_up
        actual_dir = "UP" if actual_up else "DOWN"

        row = {
            "signal_time": str(item.bar_time),
            "resolved_at": str(now),
            "action": item.lean_action,
            "confidence": item.confidence,
            "strength": item.strength,
            "entry_price": item.entry_price,
            "exit_price": current_price,
            "move_pts": move,
            "actual_direction": actual_dir,
            "pred_correct": pred_correct,
            "data_source": item.data_source,
        }
        resolved.append(row)
        _append_row(row)
        _logged_keys.add(f"{item.bar_time}_{item.lean_action}")

    _pending[:] = still_open
    if resolved:
        _write_summary()
    return resolved


def _append_row(row: dict) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    if not PAPER_LOG.exists():
        PAPER_LOG.write_text(_header(), encoding="utf-8")
    line = (
        f"{row['signal_time']},{row['resolved_at']},{row['action']},"
        f"{row['confidence']:.4f},{row['strength']},{row['entry_price']:.2f},"
        f"{row['exit_price']:.2f},{row['move_pts']:.2f},{row['actual_direction']},"
        f"{row['pred_correct']},{row['data_source']}\n"
    )
    with PAPER_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)


def _write_summary() -> None:
    if not PAPER_LOG.exists():
        return
    df = pd.read_csv(PAPER_LOG)
    if df.empty:
        return
    total = len(df)
    correct = int(df["pred_correct"].sum())
    acc = correct / total if total else 0.0
    by_strength = df.groupby("strength")["pred_correct"].agg(["count", "mean"])

    lines = [
        f"Paper trades resolved: {total}",
        f"Directional accuracy : {acc:.1%}",
        "",
        "By strength:",
    ]
    for strength, row in by_strength.iterrows():
        lines.append(f"  {strength}: n={int(row['count'])}, acc={row['mean']:.1%}")
    PAPER_SUMMARY.write_text("\n".join(lines), encoding="utf-8")


def format_resolved(rows: list[dict]) -> str:
    if not rows:
        return ""
    parts = []
    for r in rows:
        mark = "OK" if r["pred_correct"] else "WRONG"
        parts.append(
            f"  paper {mark}: {r['action']} @ {r['entry_price']:.0f} -> "
            f"{r['exit_price']:.0f} ({r['move_pts']:+.1f} pts) pred {r['actual_direction']}"
        )
    return "\n".join(parts)
