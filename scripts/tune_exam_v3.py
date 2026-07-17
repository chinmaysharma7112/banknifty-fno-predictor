"""Tune on Jul 8+9 only, then exam Jul 10 once with frozen params."""

from __future__ import annotations

import itertools
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_day_simulation_v3 import Cfg, report, run


def pnl_day(day: str, cfg: Cfg) -> float:
    c = deepcopy(cfg)
    c.day = day
    try:
        st = run(c)
    except Exception as exc:
        print(f"fail {day}: {exc}")
        return -1e9
    return st.cash - c.capital


def main():
    tune = ["2026-07-08", "2026-07-09"]
    exam = "2026-07-10"

    grid = list(
        itertools.product(
            [0.58, 0.62, 0.68],  # conf
            [0.60, 0.68],  # bank_w
            [8, 12, 15],  # hold
            [0.35, 0.50, 0.65],  # tp
            [0.15, 0.22],  # sl
            [2, 3],  # max trades
            [22.0, 30.0],  # min prem
            [55.0, 64.0],  # max prem
        )
    )
    # subsample ~40
    grid = grid[:: max(1, len(grid) // 40)]
    print(f"Tuning {len(grid)} configs on {tune} (no {exam})\n")

    best = None
    best_sum = -1e9
    for i, (conf, bw, hold, tp, sl, mt, mn, mx) in enumerate(grid, 1):
        cfg = Cfg(
            conf_min=conf,
            bank_w=bw,
            hold_min=hold,
            tp_pct=tp,
            sl_pct=sl,
            max_trades=mt,
            min_prem=mn,
            max_prem=mx,
        )
        scores = [pnl_day(d, cfg) for d in tune]
        if min(scores) <= -1e8:
            continue
        s = sum(scores)
        print(f"{i:02d} conf={conf} bw={bw} hold={hold} tp={tp} sl={sl} mt={mt} prem={mn}-{mx} -> {scores} sum={s:+.0f}")
        if s > best_sum:
            best_sum = s
            best = deepcopy(cfg)

    if best is None:
        best = Cfg()
    best.day = exam
    print(f"\nBEST tune sum={best_sum:+.0f}. Exam {exam} with frozen params...\n")
    st = run(best)
    pnl = report(st, best)
    print(f"\nEXAM RESULT: Rs {pnl:+.2f} (target +200)")
    # save best params
    out = Path("output") / "sim" / f"day_{exam.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "best_params_v3.txt").write_text(str(best), encoding="utf-8")
    sys.exit(0 if pnl >= 200 else 2)


if __name__ == "__main__":
    main()
