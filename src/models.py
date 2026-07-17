"""Dual-model training: multi-state regime + CE/PE direction + calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    FORWARD_BARS,
    LGBM_PARAMS,
    LGBM_REGIME_PARAMS,
    OPTION_MODEL,
    REGIME,
    REGIME_STATES,
    TRADING,
)
from src.hmm_regime import RegimeHMM
from src.purged_cv import sample_uniqueness


@dataclass
class ModelBundle:
    regime_model: lgb.LGBMClassifier
    lgbm_direction: lgb.LGBMClassifier
    logit_direction: Pipeline
    feature_cols: list[str]
    fill_values: pd.Series
    lgbm_pe: lgb.LGBMClassifier | None = None
    logit_pe: Pipeline | None = None
    has_pe_model: bool = False
    ce_label: str = "label_up"
    pe_label: str = ""
    ce_calibrator: IsotonicRegression | None = None
    pe_calibrator: IsotonicRegression | None = None
    calibrated: bool = False
    regime_states: tuple = REGIME_STATES
    hmm: RegimeHMM | None = None
    meta_ce: Pipeline | None = None
    meta_pe: Pipeline | None = None
    lgbm_vol: lgb.LGBMRegressor | None = None
    use_stacker: bool = False
    meta_label: Pipeline | None = None  # P(primary direction call is correct)
    use_meta_label: bool = False
    meta_label_n_fit: int = 0  # holdout rows used to fit meta-label (for shrink)

    def _prepare(self, x: pd.DataFrame) -> pd.DataFrame:
        prepared = x[self.feature_cols].copy()
        prepared = prepared.replace([np.inf, -np.inf], np.nan)
        prepared = prepared.apply(pd.to_numeric, errors="coerce")
        return prepared.fillna(self.fill_values).fillna(0)

    def _apply_cal(self, raw: np.ndarray, cal: IsotonicRegression | None) -> np.ndarray:
        if cal is None or not self.calibrated:
            return raw
        return np.clip(cal.predict(raw), 0.0, 1.0)

    def _meta_frame(
        self,
        x_prep: pd.DataFrame,
        lgbm_prob: np.ndarray,
        logit_prob: np.ndarray,
        pe_lgbm: np.ndarray,
        pe_logit: np.ndarray,
        vol_hat: np.ndarray,
        hmm_ids: np.ndarray | None,
    ) -> pd.DataFrame:
        meta = pd.DataFrame(index=x_prep.index)
        meta["m_lgbm"] = lgbm_prob
        meta["m_logit"] = logit_prob
        meta["m_pe_lgbm"] = pe_lgbm
        meta["m_pe_logit"] = pe_logit
        meta["m_vol_hat"] = vol_hat
        for c in ("forecast_vol", "ar1_pred", "vol_edge_ratio", "india_vix_z", "hurst_64"):
            meta[f"m_{c}"] = x_prep[c].to_numpy() if c in x_prep.columns else 0.0
        if hmm_ids is None:
            hmm_ids = np.zeros(len(x_prep), dtype=int)
        meta["m_hmm_hv"] = (hmm_ids == 0).astype(float)
        meta["m_hmm_trend"] = (hmm_ids == 1).astype(float)
        meta["m_hmm_mr"] = (hmm_ids == 2).astype(float)
        return meta.fillna(0.0)

    def predict_proba(self, x: pd.DataFrame) -> pd.DataFrame:
        x_prep = self._prepare(x)
        regime_proba = self.regime_model.predict_proba(x_prep)
        classes = list(self.regime_model.classes_)
        regime_cols: dict[str, np.ndarray] = {}
        for i, cls in enumerate(classes):
            name = REGIME_STATES[int(cls)] if int(cls) < len(REGIME_STATES) else str(cls)
            regime_cols[f"regime_prob_{name}"] = regime_proba[:, i]

        # HMM path when enough bars; else LGBM regime
        hmm_ids = None
        if self.hmm is not None and len(x_prep) >= 5:
            try:
                # need original columns for HMM obs — merge from x
                hmm_df = x.copy()
                for c in self.feature_cols:
                    if c not in hmm_df.columns and c in x_prep.columns:
                        hmm_df[c] = x_prep[c]
                hmm_ids = self.hmm.decode(hmm_df)
                regime_pred_id = hmm_ids
            except Exception:
                regime_pred_id = self.regime_model.predict(x_prep)
        else:
            regime_pred_id = self.regime_model.predict(x_prep)

        regime_pred = np.array(
            [
                REGIME_STATES[int(c)] if int(c) < len(REGIME_STATES) else "high_vol"
                for c in regime_pred_id
            ]
        )
        tradeable = set(REGIME.get("tradeable_states", ["trend", "mean_revert"]))
        if "regime_prob_high_vol" in regime_cols:
            regime_prob_tradeable = 1.0 - regime_cols["regime_prob_high_vol"]
        else:
            regime_prob_tradeable = np.ones(len(x_prep))

        lgbm_prob = self.lgbm_direction.predict_proba(x_prep)[:, 1]
        logit_prob = self.logit_direction.predict_proba(x_prep)[:, 1]
        ce_raw = (lgbm_prob + logit_prob) / 2.0
        ce_ensemble = self._apply_cal(ce_raw, self.ce_calibrator)

        if self.has_pe_model and self.lgbm_pe is not None and self.logit_pe is not None:
            pe_lgbm = self.lgbm_pe.predict_proba(x_prep)[:, 1]
            pe_logit = self.logit_pe.predict_proba(x_prep)[:, 1]
            pe_raw = (pe_lgbm + pe_logit) / 2.0
            pe_ensemble = self._apply_cal(pe_raw, self.pe_calibrator)
        else:
            pe_lgbm = 1.0 - lgbm_prob
            pe_logit = 1.0 - logit_prob
            pe_raw = 1.0 - ce_raw
            pe_ensemble = 1.0 - ce_ensemble

        vol_hat = (
            self.lgbm_vol.predict(x_prep)
            if self.lgbm_vol is not None
            else np.zeros(len(x_prep))
        )

        if self.use_stacker and self.meta_ce is not None:
            meta = self._meta_frame(
                x_prep, lgbm_prob, logit_prob, pe_lgbm, pe_logit, vol_hat, hmm_ids
            )
            ce_ensemble = self.meta_ce.predict_proba(meta)[:, 1]
            if self.meta_pe is not None:
                pe_ensemble = self.meta_pe.predict_proba(meta)[:, 1]
            else:
                pe_ensemble = 1.0 - ce_ensemble

        out = pd.DataFrame(index=x.index)
        for k, v in regime_cols.items():
            out[k] = v
        out["regime_pred"] = regime_pred
        out["regime_pred_id"] = regime_pred_id
        out["regime_prob"] = regime_prob_tradeable
        out["regime_tradeable"] = np.isin(regime_pred, list(tradeable))
        out["lgbm_prob"] = lgbm_prob
        out["logit_prob"] = logit_prob
        out["ce_raw"] = ce_raw
        out["ensemble_prob"] = ce_ensemble
        out["ce_ensemble"] = ce_ensemble
        out["pe_lgbm_prob"] = pe_lgbm
        out["pe_logit_prob"] = pe_logit
        out["pe_raw"] = pe_raw
        out["pe_ensemble"] = pe_ensemble
        out["vol_hat"] = vol_hat

        # Meta-label: P(primary side call is correct), shrunk toward 0.5 when
        # the meta model was fit on a small holdout (late-fold overfit guard).
        meta_label_prob = np.ones(len(x_prep))
        if self.use_meta_label and self.meta_label is not None:
            primary_up = (ce_ensemble >= pe_ensemble).astype(float)
            primary_conf = np.maximum(ce_ensemble, pe_ensemble)
            ml = pd.DataFrame(index=x_prep.index)
            ml["primary_up"] = primary_up
            ml["primary_conf"] = primary_conf
            ml["side_gap"] = np.abs(ce_ensemble - pe_ensemble)
            for c in ("forecast_vol", "vol_edge_ratio", "india_vix_z", "hurst_64", "bank_breadth"):
                ml[c] = x_prep[c].to_numpy() if c in x_prep.columns else 0.0
            raw_ml = self.meta_label.predict_proba(ml.fillna(0.0))[:, 1]
            n_fit = int(getattr(self, "meta_label_n_fit", 0) or 0)
            k = float(OPTION_MODEL.get("meta_label_shrink_k", 200))
            w = n_fit / (n_fit + k) if (n_fit + k) > 0 else 0.0
            meta_label_prob = w * raw_ml + (1.0 - w) * 0.5
        out["meta_label_prob"] = meta_label_prob
        return out


def _fit_direction_pair(
    x_calm: pd.DataFrame,
    y_calm: pd.Series,
    sample_weight: np.ndarray | None = None,
):
    lgbm = lgb.LGBMClassifier(**LGBM_PARAMS)
    fit_kw = {}
    if sample_weight is not None:
        fit_kw["sample_weight"] = sample_weight
    lgbm.fit(x_calm, y_calm, **fit_kw)
    logit = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    if sample_weight is not None:
        logit.fit(x_calm, y_calm, clf__sample_weight=sample_weight)
    else:
        logit.fit(x_calm, y_calm)
    return lgbm, logit


def _fit_isotonic(raw: np.ndarray, y: np.ndarray) -> IsotonicRegression | None:
    if len(y) < 200 or len(np.unique(y)) < 2:
        return None
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal.fit(raw, y)
    return cal


def train_models(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label_up",
) -> ModelBundle:
    """Train multiclass regime + CE/PE direction with optional calibration."""
    if label_col not in train_df.columns:
        label_col = "label_up"
    if OPTION_MODEL.get("use_fee_aware_labels", True):
        if label_col == "label_up" and "label_edge_up" in train_df.columns:
            label_col = "label_edge_up"

    x = train_df[feature_cols]
    fill_values = x.median(numeric_only=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.apply(pd.to_numeric, errors="coerce").fillna(fill_values).fillna(0)

    if "regime_id" in train_df.columns:
        y_regime = train_df["regime_id"]
    else:
        y_regime = train_df["regime_calm"]

    regime_model = lgb.LGBMClassifier(**LGBM_REGIME_PARAMS)
    regime_model.fit(x, y_regime)
    counts = y_regime.value_counts().to_dict()
    pretty = {REGIME_STATES[i]: int(counts.get(i, 0)) for i in range(3)}
    print(f"  Regime multiclass fit: {pretty}")

    if "regime_state" in train_df.columns:
        tradeable = set(REGIME.get("tradeable_states", ["trend", "mean_revert"]))
        trade_mask = train_df["regime_state"].isin(tradeable)
    else:
        trade_mask = train_df["regime_calm"] == 1

    x_fit_all = x.loc[trade_mask]
    y_dir = train_df.loc[trade_mask, label_col]

    use_cal = OPTION_MODEL.get("use_calibrated_probs", True)
    holdout = float(OPTION_MODEL.get("calib_holdout_frac", 0.20))
    n = len(x_fit_all)
    split = int(n * (1.0 - holdout)) if use_cal and n > 500 else n
    split = max(split, min(n, 200))

    x_fit, y_fit = x_fit_all.iloc[:split], y_dir.iloc[:split]
    x_cal, y_cal = x_fit_all.iloc[split:], y_dir.iloc[split:]

    # Drop NaN labels (triple-barrier timeouts)
    fit_ok = y_fit.notna()
    x_fit, y_fit = x_fit.loc[fit_ok], y_fit.loc[fit_ok]
    cal_ok = y_cal.notna()
    x_cal, y_cal = x_cal.loc[cal_ok], y_cal.loc[cal_ok]

    sw_fit = None
    if OPTION_MODEL.get("use_sample_uniqueness", True) and len(x_fit) > 0:
        # Uniqueness on full train timeline, then map to fit rows (AFML Ch.4)
        full_u = sample_uniqueness(len(train_df), horizon=FORWARD_BARS)
        u_series = pd.Series(full_u, index=train_df.index)
        sw_fit = u_series.reindex(x_fit.index).fillna(1.0).to_numpy(dtype=float)
        m = sw_fit.mean()
        if m > 0:
            sw_fit = sw_fit / m
        print(
            f"  Sample uniqueness weights: mean={sw_fit.mean():.3f} "
            f"min={sw_fit.min():.3f} max={sw_fit.max():.3f}"
        )

    lgbm_direction, logit_direction = _fit_direction_pair(x_fit, y_fit, sample_weight=sw_fit)

    ce_calibrator = None
    if use_cal and len(x_cal) >= 100 and y_cal.nunique() >= 2:
        raw = (
            lgbm_direction.predict_proba(x_cal)[:, 1]
            + logit_direction.predict_proba(x_cal)[:, 1]
        ) / 2.0
        ce_calibrator = _fit_isotonic(raw, y_cal.to_numpy())
        if ce_calibrator is not None:
            print(
                f"  CE isotonic calibrated on {len(x_cal):,} holdout rows "
                f"(label={label_col})"
            )

    lgbm_pe = logit_pe = None
    pe_calibrator = None
    has_pe = False
    pe_label = ""
    pe_col = None

    if OPTION_MODEL.get("train_pe_model", True):
        if (
            "label_pe_edge" in train_df.columns
            and OPTION_MODEL.get("use_fee_aware_labels", True)
            and train_df["label_pe_edge"].notna().sum()
            >= OPTION_MODEL.get("min_option_rows", 500)
        ):
            pe_col = "label_pe_edge"
        elif "label_edge_dn" in train_df.columns and OPTION_MODEL.get(
            "use_fee_aware_labels", True
        ):
            pe_col = "label_edge_dn"
        elif "label_pe_up" in train_df.columns and train_df[
            "label_pe_up"
        ].notna().sum() >= OPTION_MODEL.get("min_option_rows", 500):
            pe_col = "label_pe_up"
        elif "label_up" in train_df.columns:
            pe_col = "_pe_from_bnf"
            train_df = train_df.copy()
            train_df[pe_col] = (1 - train_df["label_up"]).astype(int)

        if pe_col and pe_col in train_df.columns:
            y_pe_all = train_df.loc[trade_mask, pe_col]
            y_pe_fit = y_pe_all.iloc[:split].loc[fit_ok]
            y_pe_cal = y_pe_all.iloc[split:].loc[cal_ok]
            pe_fit_ok = y_pe_fit.notna()
            y_pe_fit = y_pe_fit.loc[pe_fit_ok]
            x_pe_fit = x_fit.loc[pe_fit_ok]
            sw_pe = sw_fit[pe_fit_ok.to_numpy()] if sw_fit is not None else None
            if y_pe_fit.nunique() >= 2 and len(y_pe_fit) >= 100:
                lgbm_pe, logit_pe = _fit_direction_pair(
                    x_pe_fit, y_pe_fit, sample_weight=sw_pe
                )
                has_pe = True
                pe_label = pe_col
                print(f"  PE model trained on {pe_label} ({len(y_pe_fit):,} fit rows)")
                if use_cal and len(x_cal) >= 100 and y_pe_cal.notna().sum() >= 100:
                    y_pe_cal = y_pe_cal.dropna()
                    x_pe_cal = x_cal.reindex(y_pe_cal.index).dropna()
                    y_pe_cal = y_pe_cal.reindex(x_pe_cal.index)
                    if y_pe_cal.nunique() >= 2 and len(y_pe_cal) >= 100:
                        pe_raw = (
                            lgbm_pe.predict_proba(x_pe_cal)[:, 1]
                            + logit_pe.predict_proba(x_pe_cal)[:, 1]
                        ) / 2.0
                        pe_calibrator = _fit_isotonic(pe_raw, y_pe_cal.to_numpy())
                        if pe_calibrator is not None:
                            print(f"  PE isotonic calibrated on {len(x_pe_cal):,} holdout rows")

    # Vol regression: next |fwd_ret| (more tractable than price)
    lgbm_vol = None
    if OPTION_MODEL.get("train_vol_model", True) and "fwd_ret" in train_df.columns:
        y_vol = train_df.loc[x_fit.index, "fwd_ret"].abs()
        y_vol = y_vol.fillna(y_vol.median())
        if len(y_vol) >= 100:
            lgbm_vol = lgb.LGBMRegressor(
                learning_rate=0.05,
                num_leaves=31,
                max_depth=6,
                min_child_samples=100,
                n_estimators=200,
                verbose=-1,
                random_state=42,
            )
            vol_w = {"sample_weight": sw_fit} if sw_fit is not None else {}
            lgbm_vol.fit(x_fit, y_vol, **vol_w)
            print(f"  Vol regressor trained ({len(y_vol):,} rows)")

    # Supervised HMM regime smoother
    hmm = None
    hmm_full_path = None
    if OPTION_MODEL.get("use_hmm_regime", True) and "regime_id" in train_df.columns:
        try:
            hmm = RegimeHMM(n_states=3).fit(train_df)
            hmm_full_path = hmm.decode(train_df)  # causal forward filter
            print("  HMM regime fitted (causal forward filter)")
        except Exception as exc:
            print(f"  HMM skipped: {exc}")

    # Meta-stacker: combine GBM + logit + vol + AR + HMM on holdout
    meta_ce = meta_pe = None
    use_stacker = False
    if OPTION_MODEL.get("use_meta_stacker", True) and len(x_cal) >= 150 and y_cal.nunique() >= 2:
        pe_lgbm_c = (
            lgbm_pe.predict_proba(x_cal)[:, 1]
            if has_pe and lgbm_pe is not None
            else 1.0 - lgbm_direction.predict_proba(x_cal)[:, 1]
        )
        pe_logit_c = (
            logit_pe.predict_proba(x_cal)[:, 1]
            if has_pe and logit_pe is not None
            else 1.0 - logit_direction.predict_proba(x_cal)[:, 1]
        )
        vol_c = lgbm_vol.predict(x_cal) if lgbm_vol is not None else np.zeros(len(x_cal))
        hmm_c = None
        if hmm_full_path is not None:
            hmm_series = pd.Series(hmm_full_path, index=train_df.index)
            hmm_c = hmm_series.reindex(x_cal.index).fillna(0).to_numpy(dtype=int)
        # temporary bundle helpers
        tmp = ModelBundle(
            regime_model=regime_model,
            lgbm_direction=lgbm_direction,
            logit_direction=logit_direction,
            feature_cols=feature_cols,
            fill_values=fill_values,
        )
        meta_x = tmp._meta_frame(
            x_cal,
            lgbm_direction.predict_proba(x_cal)[:, 1],
            logit_direction.predict_proba(x_cal)[:, 1],
            pe_lgbm_c,
            pe_logit_c,
            vol_c,
            hmm_c,
        )
        meta_ce = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        meta_ce.fit(meta_x, y_cal)
        use_stacker = True
        print(f"  Meta-stacker CE fitted on {len(x_cal):,} holdout rows")
        if has_pe and pe_col and pe_col in train_df.columns:
            y_pe_cal = train_df.loc[trade_mask, pe_col].iloc[split:]
            if y_pe_cal.nunique() >= 2 and len(y_pe_cal) == len(meta_x):
                meta_pe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
                    ]
                )
                meta_pe.fit(meta_x, y_pe_cal)
                print(f"  Meta-stacker PE fitted on {len(y_pe_cal):,} holdout rows")

    # Formal meta-labeling: P(primary direction call is correct)
    meta_label = None
    use_meta_label = False
    meta_label_n_fit = 0
    min_meta = int(OPTION_MODEL.get("meta_label_min_rows", 400))
    if (
        OPTION_MODEL.get("use_meta_labeling", True)
        and len(x_cal) >= min_meta
        and y_cal.nunique() >= 2
    ):
        ce_c = (
            lgbm_direction.predict_proba(x_cal)[:, 1]
            + logit_direction.predict_proba(x_cal)[:, 1]
        ) / 2.0
        if has_pe and lgbm_pe is not None and logit_pe is not None:
            pe_c = (
                lgbm_pe.predict_proba(x_cal)[:, 1]
                + logit_pe.predict_proba(x_cal)[:, 1]
            ) / 2.0
        else:
            pe_c = 1.0 - ce_c
        primary_up = (ce_c >= pe_c).astype(int)
        y_actual = y_cal.to_numpy(dtype=int)
        y_meta = (primary_up == y_actual).astype(int)
        if len(np.unique(y_meta)) >= 2:
            ml = pd.DataFrame(index=x_cal.index)
            ml["primary_up"] = primary_up
            ml["primary_conf"] = np.maximum(ce_c, pe_c)
            ml["side_gap"] = np.abs(ce_c - pe_c)
            for c in ("forecast_vol", "vol_edge_ratio", "india_vix_z", "hurst_64", "bank_breadth"):
                ml[c] = x_cal[c].to_numpy() if c in x_cal.columns else 0.0
            meta_label = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            )
            meta_label.fit(ml.fillna(0.0), y_meta)
            use_meta_label = True
            meta_label_n_fit = len(y_meta)
            print(
                f"  Meta-label model fitted on {meta_label_n_fit:,} rows "
                f"(base correct-rate={y_meta.mean():.1%}; "
                f"shrink_w={meta_label_n_fit/(meta_label_n_fit+float(OPTION_MODEL.get('meta_label_shrink_k', 200))):.2f})"
            )
    elif OPTION_MODEL.get("use_meta_labeling", True) and len(x_cal) < min_meta:
        print(
            f"  Meta-label skipped: holdout {len(x_cal)} < min_rows {min_meta}"
        )

    return ModelBundle(
        regime_model=regime_model,
        lgbm_direction=lgbm_direction,
        logit_direction=logit_direction,
        feature_cols=feature_cols,
        fill_values=fill_values,
        lgbm_pe=lgbm_pe,
        logit_pe=logit_pe,
        has_pe_model=has_pe,
        ce_label=label_col,
        pe_label=pe_label,
        ce_calibrator=ce_calibrator,
        pe_calibrator=pe_calibrator,
        calibrated=bool(ce_calibrator is not None or pe_calibrator is not None),
        regime_states=REGIME_STATES,
        hmm=hmm,
        meta_ce=meta_ce,
        meta_pe=meta_pe,
        lgbm_vol=lgbm_vol,
        use_stacker=use_stacker,
        meta_label=meta_label,
        use_meta_label=use_meta_label,
        meta_label_n_fit=meta_label_n_fit,
    )


def generate_signals(
    probs: pd.DataFrame,
    regime_mask: pd.Series,
    confidence: float | None = None,
) -> pd.DataFrame:
    """Produce trade signals gated by multi-state regime + model agreement."""
    threshold = confidence or TRADING["confidence_threshold"]
    loose = OPTION_MODEL.get("loose_gates", False)
    signals = pd.DataFrame(index=probs.index)
    signals["regime_ok"] = (
        pd.Series(True, index=probs.index)
        if loose
        else regime_mask.astype(bool)
    )
    if not loose and "regime_tradeable" in probs.columns:
        signals["regime_ok"] = signals["regime_ok"] & probs["regime_tradeable"].astype(
            bool
        )
    if "regime_pred" in probs.columns:
        signals["regime_pred"] = probs["regime_pred"].values

    ce = probs["ce_ensemble"] if "ce_ensemble" in probs.columns else probs["ensemble_prob"]
    pe = probs["pe_ensemble"] if "pe_ensemble" in probs.columns else (1.0 - ce)

    lgbm_ce_up = probs["lgbm_prob"] >= 0.5
    logit_ce_up = probs["logit_prob"] >= 0.5
    signals["ce_models_agree"] = lgbm_ce_up == logit_ce_up

    if "pe_lgbm_prob" in probs.columns:
        pe_lgbm_up = probs["pe_lgbm_prob"] >= 0.5
        pe_logit_up = probs["pe_logit_prob"] >= 0.5
        signals["pe_models_agree"] = pe_lgbm_up == pe_logit_up
    else:
        signals["pe_models_agree"] = signals["ce_models_agree"]

    pred_up = np.where(ce >= pe, 1, 0)
    signals["pred_up"] = pred_up
    signals["ce_ensemble"] = ce
    signals["pe_ensemble"] = pe
    signals["ensemble_prob"] = np.where(pred_up == 1, ce, pe)
    signals["confidence"] = np.where(pred_up == 1, ce, pe)

    signals["models_agree"] = np.where(
        pred_up == 1,
        signals["ce_models_agree"],
        signals["pe_models_agree"],
    )
    if loose:
        signals["models_agree"] = pd.Series(True, index=signals.index)

    conf_ok = (
        pd.Series(True, index=signals.index)
        if loose
        else (signals["confidence"] >= threshold)
    )
    signals["take_trade"] = (
        signals["regime_ok"] & signals["models_agree"] & conf_ok
    )

    # Formal meta-label gate (disabled under loose_gates ablation)
    if (
        not loose
        and "meta_label_prob" in probs.columns
        and OPTION_MODEL.get("use_meta_labeling", True)
    ):
        ml_thresh = float(OPTION_MODEL.get("meta_label_threshold", 0.55))
        signals["meta_label_prob"] = probs["meta_label_prob"].values
        signals["take_trade"] = signals["take_trade"] & (
            signals["meta_label_prob"] >= ml_thresh
        )

    signals["signal"] = 0
    signals.loc[signals["take_trade"] & (signals["pred_up"] == 1), "signal"] = 1
    signals.loc[signals["take_trade"] & (signals["pred_up"] == 0), "signal"] = -1
    return signals


def save_model(bundle: ModelBundle, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model(path: str | Path) -> ModelBundle:
    bundle = joblib.load(path)
    for attr, default in (
        ("has_pe_model", False),
        ("lgbm_pe", None),
        ("logit_pe", None),
        ("ce_calibrator", None),
        ("pe_calibrator", None),
        ("calibrated", False),
        ("regime_states", REGIME_STATES),
        ("hmm", None),
        ("meta_ce", None),
        ("meta_pe", None),
        ("lgbm_vol", None),
        ("use_stacker", False),
        ("meta_label", None),
        ("use_meta_label", False),
        ("meta_label_n_fit", 0),
    ):
        if not hasattr(bundle, attr):
            setattr(bundle, attr, default)
    return bundle
