"""Tune sim params on days BEFORE exam day, then run exam day once."""

from __future__ import annotations

import itertools
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_day_simulation_v2 import SimConfig, run_sim, write_report


def score_day(day: str, cfg: SimConfig) -> float:
    c = deepcopy(cfg)
    c.day = day
    try:
        state = run_sim(c)
    except FileNotFoundError as exc:
        print(f"  skip {day}: {exc}")
        return -1e9
    return state.cash - c.capital


def main() -> None:
    exam = "2026-07-10"
    tune_days = ["2026-07-08", "2026-07-09"]

    grid = {
        "confidence": [0.72, 0.78, 0.82],
        "hold_minutes": [6, 8, 10],
        "sl_premium_pct": [0.18, 0.22],
        "tp_premium_pct": [0.30, 0.40],
        "max_trades": [3, 4],
        "min_premium": [18.0, 25.0],
        "max_premium": [55.0, 62.0],
        "bank_weight_entry": [0.65, 0.70],
    }

    keys = list(grid.keys())
    best_cfg = None
    best_score = -1e9
    tested = 0

    # Limit combinations for runtime — random-ish subset via step
    combos = list(itertools.product(*[grid[k] for k in keys]))
    # take every Nth to keep ~40 runs
    step = max(1, len(combos) // 36)
    combos = combos[::step]
    print(f"Tuning on {tune_days} | {len(combos)} configs (no {exam} peek)\n")

    for vals in combos:
        params = dict(zip(keys, vals))
        cfg = SimConfig(day=tune_days[0], **params)
        scores = []
        ok = True
        for d in tune_days:
            s = score_day(d, cfg)
            if s <= -1e8:
                ok = False
                break
            scores.append(s)
        if not ok:
            continue
        total = sum(scores)
        tested += 1
        print(f"  cfg#{tested} {params} -> {tune_days[0]}={scores[0]:+.0f} {tune_days[1]}={scores[1]:+.0f} sum={total:+.0f}")
        if total > best_score:
            best_score = total
            best_cfg = deepcopy(cfg)
            best_cfg.day = exam

    if best_cfg is None:
        print("No valid tune configs — using defaults")
        best_cfg = SimConfig(day=exam)

    print(f"\nBest tune sum P&L={best_score:+.0f} on {tune_days}")
    print(f"Frozen params for exam {exam}:")
    for k in keys:
        print(f"  {k}={getattr(best_cfg, k)}")

    print(f"\n=== EXAM RUN {exam} (first/only with these params) ===\n")
    state = run_sim(best_cfg)
    write_report(state, best_cfg)
    pnl = state.cash - best_cfg.capital
    print(f"\nEXAM NET P&L: Rs {pnl:+.2f} (target +200)")
    sys.exit(0 if pnl >= 200 else 2)


if __name__ == "__main__":
    main()
