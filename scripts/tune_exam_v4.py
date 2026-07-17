"""Tune v4 on Jul 8+9 ONLY. Freeze best params. Exam Jul 10 once."""

from __future__ import annotations

import itertools
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_day_simulation_v4 import Cfg, report, run


def pnl_day(day: str, cfg: Cfg) -> tuple[float, int]:
    c = deepcopy(cfg)
    c.day = day
    c.quiet = True
    try:
        st = run(c)
    except Exception as exc:
        print(f"fail {day}: {exc}")
        return -1e9, 0
    return st.cash - c.capital, len(st.trades)


def main():
    tune_days = ["2026-07-08", "2026-07-09"]
    exam = "2026-07-10"

    print("Warm train caches (pre-exam cutoffs only)...")
    for d in tune_days:
        run(Cfg(day=d, quiet=True, max_trades=0))

    grid = list(
        itertools.product(
            [0.52, 0.55, 0.58],
            [0.52, 0.55, 0.60],
            [60, 75, 90],
            [0.30, 0.35, 0.42],
            [0.14, 0.18],
            [48.0, 55.0],
            [40.0, 55.0],
            [40.0, 60.0],
        )
    )
    step = max(1, len(grid) // 28)
    grid = grid[::step]
    print(f"Tuning {len(grid)} configs on {tune_days} only\n")

    best = None
    best_key = (-1e18, -1e18)
    best_scores = None
    for i, (conf, bw, hold, tp, sl, mn, pb, sb) in enumerate(grid, 1):
        cfg = Cfg(
            conf_min=conf,
            bank_w=bw,
            hold_min=hold,
            tp_pct=tp,
            sl_pct=sl,
            max_trades=1,
            min_prem=mn,
            max_prem=68.0,
            pullback_pts=pb,
            session_bias_pts=sb,
            quiet=True,
        )
        scores = []
        ntr = []
        for d in tune_days:
            p, n = pnl_day(d, cfg)
            scores.append(p)
            ntr.append(n)
        if min(scores) <= -1e8:
            continue
        s = sum(scores)
        # Prefer: both days not catastrophic, then max sum, prefer having trades
        key = (min(scores), s, sum(ntr))
        print(
            f"{i:02d} conf={conf} bw={bw} hold={hold} tp={tp} sl={sl} "
            f"prem>={mn} pb={pb} sb={sb} -> pnl={scores} trades={ntr} sum={s:+.0f}"
        )
        if key > best_key:
            best_key = key
            best_scores = scores
            best = deepcopy(cfg)

    if best is None:
        best = Cfg(max_trades=1)
    print(f"\nBEST on tune days {tune_days}: scores={best_scores}")
    print(repr(best))

    # Warm exam train (still cut before exam day)
    print(f"\n=== EXAM {exam} (frozen params, train < {exam}) ===\n")
    best.day = exam
    best.quiet = False
    st = run(best)
    pnl = report(st, best)
    out = Path("output") / "sim" / f"day_{exam.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "best_params_v4.txt").write_text(repr(best), encoding="utf-8")
    print(f"\nEXAM RESULT: Rs {pnl:+.2f} (target +200)")
    sys.exit(0 if pnl >= 200 else 2)


if __name__ == "__main__":
    main()
