"""
Freeze-safe diagnostics for catalyst_v1:
  - LGBM gain importance (USDINR vs FII/DII vs OHLC)
  - Optional saturated-window importance (dates with non-null FII)

Does not change LGBM params or trading gates.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import DAILY_DATA, DAILY_DIAG_DIR, DAILY_LGBM_PARAMS
from src.daily_data import build_daily_panel, load_daily_csv
from src.daily_features import add_daily_features, daily_feature_columns
from src.fii_dii import load_fii_dii


def _importance_table(bundle_model: lgb.LGBMClassifier, feature_cols: list[str]) -> pd.DataFrame:
    gain = bundle_model.booster_.feature_importance(importance_type="gain")
    split = bundle_model.booster_.feature_importance(importance_type="split")
    out = pd.DataFrame(
        {"feature": feature_cols, "gain": gain, "split": split}
    ).sort_values("gain", ascending=False)
    out["gain_pct"] = out["gain"] / max(float(out["gain"].sum()), 1e-12)
    return out.reset_index(drop=True)


def _fit_direction(train: pd.DataFrame, feature_cols: list[str]) -> lgb.LGBMClassifier:
    y = train["label_tb_up"].dropna()
    x = train.loc[y.index, feature_cols].replace([np.inf, -np.inf], np.nan)
    fill = x.median(numeric_only=True)
    x = x.fillna(fill).fillna(0)
    model = lgb.LGBMClassifier(**DAILY_LGBM_PARAMS)
    model.fit(x, y.astype(int))
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DAILY_DATA))
    parser.add_argument("--exclude-from", default="2026-05-12")
    parser.add_argument("--forward-days", type=int, default=2)
    args = parser.parse_args()

    panel = build_daily_panel(load_daily_csv(args.data))
    cut = pd.Timestamp(args.exclude_from)
    panel = panel.loc[panel.index < cut]
    featured = add_daily_features(panel, forward_days=args.forward_days, refresh_vix=False)
    featured = featured.dropna(subset=["ret_1d", "vol_ema"])
    feats = daily_feature_columns(featured)

    out_dir = Path(DAILY_DIAG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Full available panel importance (last 24m train window style) ---
    end = featured.index.max()
    start_24 = end - pd.DateOffset(months=24)
    train_full = featured.loc[start_24:end].dropna(subset=["label_tb_up"])
    model_full = _fit_direction(train_full, feats)
    imp_full = _importance_table(model_full, feats)
    imp_full.to_csv(out_dir / "feature_importance_gain_h2d.csv", index=False)

    # --- FII-saturated subset only ---
    sat = featured.loc[featured["fii_net"].notna()].dropna(subset=["label_tb_up"])
    fii_cov = load_fii_dii(refresh=False)
    sat_report = {
        "fii_cache_rows": int(len(fii_cov)),
        "fii_cache_start": str(fii_cov["date"].min().date()) if len(fii_cov) else None,
        "fii_cache_end": str(fii_cov["date"].max().date()) if len(fii_cov) else None,
        "saturated_rows": int(len(sat)),
        "saturated_start": str(sat.index.min().date()) if len(sat) else None,
        "saturated_end": str(sat.index.max().date()) if len(sat) else None,
        "note": (
            "Path A (FII-saturated WF) is not viable with current cache: "
            "only ~months of continuous FII vs 24m train requirement. "
            "Need Path B backfill to 2015/2018+ first."
        ),
    }
    if len(sat) >= 80:
        model_sat = _fit_direction(sat, feats)
        imp_sat = _importance_table(model_sat, feats)
        imp_sat.to_csv(out_dir / "feature_importance_fii_saturated_h2d.csv", index=False)
    else:
        imp_sat = pd.DataFrame()

    def _group_share(imp: pd.DataFrame) -> dict:
        if imp.empty:
            return {}
        usdinr = float(imp.loc[imp["feature"].str.startswith("usdinr"), "gain_pct"].sum())
        fii = float(
            imp.loc[imp["feature"].str.startswith(("fii_", "dii_")), "gain_pct"].sum()
        )
        vix = float(imp.loc[imp["feature"].str.startswith("india_vix"), "gain_pct"].sum())
        return {
            "usdinr": usdinr,
            "fii_dii": fii,
            "india_vix": vix,
            "bank_ohlc_other": float(max(0.0, 1.0 - usdinr - fii - vix)),
        }

    top_full = imp_full.head(15)[["feature", "gain", "gain_pct", "split"]].to_dict(orient="records")
    top_sat = (
        imp_sat.head(15)[["feature", "gain", "gain_pct", "split"]].to_dict(orient="records")
        if not imp_sat.empty
        else []
    )

    meta = {
        "train_window_full": {"start": str(start_24.date()), "end": str(end.date()), "n": int(len(train_full))},
        "group_gain_share_full": _group_share(imp_full),
        "group_gain_share_fii_saturated": _group_share(imp_sat),
        "top15_full": top_full,
        "top15_fii_saturated": top_sat,
        "fii_saturation": sat_report,
    }
    (out_dir / "feature_importance_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    print("=== GROUP GAIN SHARE (last ~24m fit) ===")
    for k, v in meta["group_gain_share_full"].items():
        print(f"  {k}: {v:.3f}")
    print("=== TOP 10 ===")
    print(imp_full.head(10).to_string(index=False))
    print("=== FII SATURATION ===")
    print(json.dumps(sat_report, indent=2))
    if not imp_sat.empty:
        print("=== GROUP GAIN SHARE (FII-saturated rows only) ===")
        for k, v in meta["group_gain_share_fii_saturated"].items():
            print(f"  {k}: {v:.3f}")
    print(f"Wrote {out_dir / 'feature_importance_gain_h2d.csv'}")


if __name__ == "__main__":
    main()
