"""Daily model train/predict — flattened stack (no meta-label cascade)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    DAILY_LGBM_PARAMS,
    DAILY_LGBM_REGIME_PARAMS,
    DAILY_TRADING,
    REGIME,
    REGIME_STATES,
)


@dataclass
class DailyModelBundle:
    regime_model: lgb.LGBMClassifier
    lgbm: lgb.LGBMClassifier
    logit: Pipeline
    feature_cols: list[str]
    fill_values: pd.Series
    forward_days: int
    label_col: str = "label_tb_up"

    def _prepare(self, x: pd.DataFrame) -> pd.DataFrame:
        p = x[self.feature_cols].replace([np.inf, -np.inf], np.nan)
        p = p.apply(pd.to_numeric, errors="coerce")
        return p.fillna(self.fill_values).fillna(0)

    def predict_proba(self, x: pd.DataFrame) -> pd.DataFrame:
        xp = self._prepare(x)
        regime_id = self.regime_model.predict(xp)
        regime_pred = np.array(
            [
                REGIME_STATES[int(c)] if int(c) < len(REGIME_STATES) else "high_vol"
                for c in regime_id
            ]
        )
        tradeable = set(REGIME.get("tradeable_states", ["trend", "mean_revert"]))
        lgbm_p = self.lgbm.predict_proba(xp)[:, 1]
        logit_p = self.logit.predict_proba(xp)[:, 1]
        ens = (lgbm_p + logit_p) / 2.0
        out = pd.DataFrame(index=x.index)
        out["regime_pred"] = regime_pred
        out["regime_tradeable"] = np.isin(regime_pred, list(tradeable))
        out["lgbm_prob"] = lgbm_p
        out["logit_prob"] = logit_p
        out["ensemble_prob"] = ens
        out["ce_ensemble"] = ens
        out["pe_ensemble"] = 1.0 - ens
        return out


def train_daily_models(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label_tb_up",
    forward_days: int = 2,
) -> DailyModelBundle:
    if label_col not in train_df.columns:
        label_col = "label_up"
    x = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    fill = x.median(numeric_only=True)
    x = x.apply(pd.to_numeric, errors="coerce").fillna(fill).fillna(0)

    y_reg = train_df["regime_id"] if "regime_id" in train_df.columns else pd.Series(1, index=train_df.index)
    regime_model = lgb.LGBMClassifier(**DAILY_LGBM_REGIME_PARAMS)
    regime_model.fit(x, y_reg)

    tradeable = set(REGIME.get("tradeable_states", ["trend", "mean_revert"]))
    if "regime_state" in train_df.columns:
        mask = train_df["regime_state"].isin(tradeable)
    else:
        mask = pd.Series(True, index=train_df.index)

    y = train_df.loc[mask, label_col]
    xx = x.loc[mask]
    ok = y.notna()
    xx, y = xx.loc[ok], y.loc[ok]
    if y.nunique() < 2 or len(y) < 80:
        raise ValueError(f"Insufficient daily labels: n={len(y)} unique={y.nunique()}")

    lgbm = lgb.LGBMClassifier(**DAILY_LGBM_PARAMS)
    lgbm.fit(xx, y)
    logit = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42))]
    )
    logit.fit(xx, y)
    print(f"  Daily models fit on {len(y):,} rows label={label_col} h={forward_days}")
    return DailyModelBundle(
        regime_model=regime_model,
        lgbm=lgbm,
        logit=logit,
        feature_cols=feature_cols,
        fill_values=fill,
        forward_days=forward_days,
        label_col=label_col,
    )


def generate_daily_signals(
    probs: pd.DataFrame,
    regime_ok: pd.Series,
    confidence: float | None = None,
) -> pd.DataFrame:
    thr = confidence if confidence is not None else DAILY_TRADING["confidence_threshold"]
    s = pd.DataFrame(index=probs.index)
    s["regime_ok"] = regime_ok.astype(bool)
    if "regime_tradeable" in probs.columns:
        s["regime_ok"] &= probs["regime_tradeable"].astype(bool)
    ens = probs["ensemble_prob"]
    s["confidence"] = np.maximum(ens, 1.0 - ens)
    s["pred_up"] = (ens >= 0.5).astype(int)
    s["models_agree"] = (probs["lgbm_prob"] >= 0.5) == (probs["logit_prob"] >= 0.5)
    s["take_trade"] = s["regime_ok"] & s["models_agree"] & (s["confidence"] >= thr)
    s["signal"] = 0
    s.loc[s["take_trade"] & (s["pred_up"] == 1), "signal"] = 1
    s.loc[s["take_trade"] & (s["pred_up"] == 0), "signal"] = -1
    return s


def save_daily_model(bundle: DailyModelBundle, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path
