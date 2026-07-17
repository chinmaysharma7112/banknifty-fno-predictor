"""
Daily / multi-day baseline: build features, lookahead audit, purged WF + DSR.

Does not touch the frozen intraday OHLC stack.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from config import (
    DAILY_DATA,
    DAILY_DIAG_DIR,
    DAILY_DSR_TRIALS,
    FORWARD_DAYS,
)
from src.daily_data import build_daily_panel, load_daily_csv
from src.daily_features import (
    add_daily_features,
    audit_daily_lookahead,
    daily_feature_columns,
)
from src.daily_pipeline import run_daily_walk_forward
from src.fii_dii import coverage_report, load_fii_dii
from src.usdinr import load_usdinr


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily multi-day purged WF + DSR")
    parser.add_argument("--data", default=str(DAILY_DATA))
    parser.add_argument("--forward-days", type=int, default=FORWARD_DAYS)
    parser.add_argument("--trials", type=int, default=DAILY_DSR_TRIALS["n_trials"])
    parser.add_argument(
        "--start-date",
        default=None,
        help="Truncate panel to dates on/after this (Path A regime framing; freeze-safe)",
    )
    parser.add_argument(
        "--exclude-from",
        default="2026-05-12",
        help="Drop dates on/after this (iteration slice), with buffer already in daily closes",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Optional suffix for output artifacts (e.g. _post2021)",
    )
    args = parser.parse_args()

    h = args.forward_days
    print(f"Daily baseline FORWARD_DAYS={h}")
    print(f"Loading {args.data}")
    raw = load_daily_csv(args.data)
    panel = build_daily_panel(raw)
    if args.start_date:
        start = __import__("pandas").Timestamp(args.start_date)
        panel = panel.loc[panel.index >= start]
        print(f"Path A truncate start>={args.start_date}")
    # Exclude intraday iteration period from daily validation too
    cut = __import__("pandas").Timestamp(args.exclude_from)
    panel = panel.loc[panel.index < cut]
    print(f"panel days={len(panel)}  {panel.index.min().date()} -> {panel.index.max().date()}")

    featured = add_daily_features(panel, forward_days=h, refresh_vix=False)
    featured = featured.dropna(subset=["ret_1d", "vol_ema"])
    feats = daily_feature_columns(featured)
    audit = audit_daily_lookahead(featured, feats)
    print(f"lookahead audit ok={audit['ok']} feats={audit['n_features']} notes={audit['notes']}")
    if not audit["ok"]:
        raise SystemExit(f"Lookahead audit failed: {audit}")

    # Label coverage
    tb = featured["label_tb_up"].dropna()
    print(f"label_tb_up rate={float(tb.mean()):.3f} n={len(tb):,}")

    overall, folds, dsr_info = run_daily_walk_forward(
        featured, feats, forward_days=h, n_trials=args.trials
    )
    s = overall.summary
    dsr = dsr_info.get("dsr", {})

    print("\n===== DAILY COMBINED OOS =====")
    print(
        f"trades={s.get('trades')} win={s.get('win_rate')} "
        f"sharpe={s.get('sharpe_daily')} pnl={s.get('total_pnl')} dd={s.get('max_drawdown')}"
    )
    print(
        f"DSR={dsr.get('dsr')} PSR0={dsr.get('psr_zero')} "
        f"SR_ann={dsr.get('sr_annual')} sig95={dsr.get('significant_95')} T={dsr.get('n_obs')}"
    )

    out = Path(DAILY_DIAG_DIR)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"_h{h}d"
    if not tag.startswith("_"):
        tag = "_" + tag
    folds.to_csv(out / f"fold_oos{tag}.csv", index=False)
    overall.trades.to_csv(out / f"trades{tag}.csv")
    meta = {
        "baseline_id": "2026-07-12-daily-freeze-v1",
        "experiment_tag": "catalyst_v1" if not args.start_date else f"catalyst_v1_start_{args.start_date}",
        "forward_days": h,
        "purge_days": h,
        "embargo_days": h,
        "data": args.data,
        "start_date": args.start_date,
        "exclude_from": args.exclude_from,
        "panel_start": str(panel.index.min().date()),
        "panel_end": str(panel.index.max().date()),
        "n_features": len(feats),
        "features": feats,
        "lookahead_audit": audit,
        "catalyst_coverage": {
            "fii_dii": coverage_report(load_fii_dii(refresh=False), panel.index),
            "usdinr_rows": int(len(load_usdinr(refresh=False))),
            "usdinr_non_null_on_panel": int(featured["usdinr"].notna().sum())
            if "usdinr" in featured.columns
            else 0,
            "fii_non_null_on_panel": int(featured["fii_net"].notna().sum())
            if "fii_net" in featured.columns
            else 0,
        },
        "summary": s,
        "dsr": dsr,
        "execution_window": "15:00-15:25 IST (EOD; daily bars ≈ post-close decision)",
    }
    (out / f"meta{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"Wrote {out / f'meta{tag}.json'}")


if __name__ == "__main__":
    main()
