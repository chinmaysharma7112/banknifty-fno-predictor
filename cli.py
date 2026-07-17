#!/usr/bin/env python3
"""
Unified Bank Nifty predictor — run any horizon from one project.

Horizons
  min   1-minute bars, 2-min forward (LightGBM + options) — project root
  sec   1-second ticks, 2/5/10/20/30s CE/PE paper
  day   EOD / multi-day bars, 1–5 day forward

Examples
  python cli.py min backtest
  python cli.py min live --watch 30
  python cli.py min monitor
  python cli.py min record-1s --strike-band 30
  python cli.py min kite-login

  python cli.py sec paper --dry-run
  python cli.py sec paper --ml --seconds 3600
  python cli.py sec blind

  python cli.py day baseline --forward-days 2
  python cli.py day fii-backfill --archive data.csv

Any extra flags after the mode are passed through to the underlying script.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEC_ROOT = ROOT / "horizons" / "sec"
DAY_ROOT = ROOT / "horizons" / "day"
PY = sys.executable


def _run(script: Path, cwd: Path, extra: list[str]) -> int:
    if not script.exists():
        print(f"Missing script: {script}")
        return 1
    cmd = [PY, str(script), *extra]
    print(f"$ {' '.join(cmd)}  (cwd={cwd.name})")
    return subprocess.run(cmd, cwd=str(cwd)).returncode


def _dispatch_min(mode: str, extra: list[str]) -> int:
    if mode == "backtest":
        return subprocess.run([PY, str(ROOT / "main.py"), *extra], cwd=str(ROOT)).returncode
    if mode == "live":
        return subprocess.run([PY, str(ROOT / "main.py"), "--live", *extra], cwd=str(ROOT)).returncode
    if mode == "monitor":
        return subprocess.run([PY, str(ROOT / "main.py"), "--monitor", *extra], cwd=str(ROOT)).returncode
    if mode == "train":
        return subprocess.run(
            [PY, str(ROOT / "main.py"), "--train-live-model", *extra], cwd=str(ROOT)
        ).returncode
    if mode == "kite-login":
        return _run(ROOT / "scripts" / "kite_login.py", ROOT, extra)
    if mode == "record-1s":
        return _run(ROOT / "scripts" / "record_bnf_options_1s.py", ROOT, extra)
    if mode == "fetch-kite":
        return _run(ROOT / "scripts" / "fetch_all_kite_data.py", ROOT, extra)
    print(f"Unknown min mode: {mode}")
    return 2


def _dispatch_sec(mode: str, extra: list[str]) -> int:
    scripts = {
        "paper": SEC_ROOT / "scripts" / "run_paper_sec.py",
        "blind": SEC_ROOT / "scripts" / "sim_blind_jul10_sec.py",
        "policy-check": SEC_ROOT / "scripts" / "check_policy.py",
        "train-river": SEC_ROOT / "scripts" / "train_river_offline.py",
        "query-record": SEC_ROOT / "scripts" / "query_record.py",
        "kite-login": SEC_ROOT / "scripts" / "kite_login.py",
        "warm-cache": SEC_ROOT / "scripts" / "warm_instruments_cache.py",
    }
    script = scripts.get(mode)
    if script is None:
        print(f"Unknown sec mode: {mode}")
        return 2
    return _run(script, SEC_ROOT, extra)


def _dispatch_day(mode: str, extra: list[str]) -> int:
    scripts = {
        "baseline": DAY_ROOT / "scripts" / "run_daily_baseline.py",
        "diagnose": DAY_ROOT / "scripts" / "diagnose_catalyst_importance.py",
        "macro-fetch": DAY_ROOT / "scripts" / "fetch_macro_daily.py",
        "fii-backfill": DAY_ROOT / "scripts" / "backfill_fii_dii.py",
    }
    script = scripts.get(mode)
    if script is None:
        print(f"Unknown day mode: {mode}")
        return 2
    return _run(script, DAY_ROOT, extra)


MODES = {
    "min": {
        "help": "1-minute / 2-min forward stack (project root)",
        "modes": "backtest | live | monitor | train | kite-login | record-1s | fetch-kite",
        "dispatch": _dispatch_min,
    },
    "sec": {
        "help": "1-second CE/PE paper stack",
        "modes": "paper | blind | policy-check | train-river | query-record | kite-login | warm-cache",
        "dispatch": _dispatch_sec,
    },
    "day": {
        "help": "EOD / multi-day stack",
        "modes": "baseline | diagnose | macro-fetch | fii-backfill",
        "dispatch": _dispatch_day,
    },
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Bank Nifty unified CLI — min / sec / day horizons",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "horizon",
        choices=sorted(MODES),
        help="Prediction horizon stack",
    )
    ap.add_argument("mode", help="Mode within the horizon (see epilog)")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="Flags passed to underlying script")
    args = ap.parse_args()

    extra = [x for x in args.extra if x != "--"]
    info = MODES[args.horizon]
    print(f"horizon={args.horizon}  ({info['help']})")
    print(f"available modes: {info['modes']}")
    return info["dispatch"](args.mode, extra)


if __name__ == "__main__":
    raise SystemExit(main())
