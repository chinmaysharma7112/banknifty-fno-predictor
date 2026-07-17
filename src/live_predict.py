"""Live forward prediction on fresh public data — no broker authorization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from config import (
    KITE_TRAIN,
    LIVE_SYMBOLS,
    LIVE_TRAIN,
    MERGED_DIR,
    MODEL_DIR,
    MONITOR,
    PAPER_CAPITALS,
    STRIKE_SELECT,
    TARGET_SYMBOL,
    TRADING,
)
from src.data_loader import build_aligned_panel, filter_session
from src.features import add_features, feature_columns, training_label_column
from src.fetch_public_data import fetch_live_primary
from src.kite_client import (
    DEFAULT_KITE_HISTORY,
    fetch_kite_historical,
    fetch_kite_live,
    kite_configured,
)
from src.models import ModelBundle, generate_signals, load_model, save_model, train_models
from src.regime_filter import apply_regime_filter

DEFAULT_MODEL_PATH = MODEL_DIR / "live_bundle.joblib"
DEFAULT_MERGED = MERGED_DIR / "combined_fno_1min.csv"


@dataclass
class LiveSignal:
    timestamp: pd.Timestamp
    bar_time_ist: str
    direction: str
    pred_up: int
    confidence: float
    take_trade: bool
    regime_ok: bool
    models_agree: bool
    lgbm_prob: float
    logit_prob: float
    banknifty_close: float
    data_as_of: str
    note: str
    regime_pred: str = "unknown"
    lean_action: str = "WAIT"
    strength: str = "WEAK"
    data_source: str = "yahoo"
    fut_symbol: str = ""
    option_strike: float = 0.0
    option_expiry: str = ""
    ce_symbol: str = ""
    pe_symbol: str = ""
    ce_ltp: float = 0.0
    pe_ltp: float = 0.0
    recommended_option: str = ""
    option_cost_inr: float = 0.0
    has_option_data: bool = False
    strike_pick_reason: str = ""
    alternate_strikes: str = ""
    option_oi: float = 0.0
    option_ltp: float = 0.0
    pe_ensemble: float = 0.0
    ce_ensemble: float = 0.0
    has_pe_model: bool = False

    def to_dict(self) -> dict:
        return {
            "timestamp": str(self.timestamp),
            "bar_time_ist": self.bar_time_ist,
            "direction": self.direction,
            "pred_up": self.pred_up,
            "confidence": self.confidence,
            "take_trade": self.take_trade,
            "regime_ok": self.regime_ok,
            "regime_pred": self.regime_pred,
            "models_agree": self.models_agree,
            "lgbm_prob": self.lgbm_prob,
            "logit_prob": self.logit_prob,
            "banknifty_close": self.banknifty_close,
            "data_as_of": self.data_as_of,
            "note": self.note,
            "lean_action": self.lean_action,
            "strength": self.strength,
            "data_source": self.data_source,
            "fut_symbol": self.fut_symbol,
            "option_strike": self.option_strike,
            "ce_symbol": self.ce_symbol,
            "pe_symbol": self.pe_symbol,
            "ce_ltp": self.ce_ltp,
            "pe_ltp": self.pe_ltp,
            "recommended_option": self.recommended_option,
            "option_cost_inr": self.option_cost_inr,
            "has_option_data": self.has_option_data,
            "strike_pick_reason": self.strike_pick_reason,
            "alternate_strikes": self.alternate_strikes,
            "option_oi": self.option_oi,
            "option_ltp": self.option_ltp,
            "pe_ensemble": self.pe_ensemble,
            "ce_ensemble": self.ce_ensemble,
            "has_pe_model": self.has_pe_model,
        }


def lean_action_from_signal(pred_up: int, confidence: float) -> str:
    """Always show directional bias as BUY or SELL."""
    return "BUY" if pred_up == 1 else "SELL"


def signal_strength(
    confidence: float,
    take_trade: bool,
    alert_threshold: float | None = None,
) -> str:
    alert_threshold = alert_threshold or MONITOR["alert_confidence_threshold"]
    if take_trade:
        return "STRONG"
    if confidence >= alert_threshold:
        return "MODERATE"
    return "WEAK"


def _training_window() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Historical slice ending before the Yahoo live overlap window."""
    now = pd.Timestamp.now().tz_localize(None)
    train_end = now.normalize() - pd.Timedelta(days=LIVE_TRAIN["exclude_recent_days"])
    train_start = train_end - pd.DateOffset(months=LIVE_TRAIN["months"])
    return train_start, train_end


def load_training_slice(
    merged_path: Path,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
) -> pd.DataFrame:
    """Load only primary symbols and training date range from large merged CSV."""
    wanted = set(LIVE_SYMBOLS)
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        merged_path,
        chunksize=1_000_000,
        parse_dates=["timestamp"],
    ):
        part = chunk.loc[chunk["symbol"].isin(wanted)]
        part = part.loc[
            (part["timestamp"] >= train_start) & (part["timestamp"] < train_end)
        ]
        if not part.empty:
            chunks.append(part)

    if not chunks:
        raise ValueError(
            f"No training rows between {train_start} and {train_end} in {merged_path}"
        )
    return pd.concat(chunks, ignore_index=True)


def _train_from_raw(
    raw: pd.DataFrame,
    model_path: Path,
    label: str,
) -> ModelBundle:
    """Shared train path from long-format OHLCV rows."""
    panel = build_aligned_panel(raw)
    featured = add_features(panel)
    featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])

    if len(featured) < 2000:
        raise ValueError(f"Too few training rows ({len(featured)}) for {label}")

    feats = feature_columns(featured)
    label_col = training_label_column(featured)
    if label_col == "label_up_train":
        print(f"  Training label: CE premium direction (option-aware)")
    bundle = train_models(featured, feats, label_col=label_col)
    if bundle.has_pe_model:
        print(f"  Dual PE model: ON ({bundle.pe_label})")
    else:
        print("  Dual PE model: OFF (using CE mirror)")
    save_model(bundle, model_path)
    print(f"Saved model -> {model_path} ({len(featured):,} training bars)")
    return bundle


def train_live_model(
    merged_path: Path | None = None,
    model_path: Path | None = None,
) -> ModelBundle:
    """
    Train on historical merged data (not Yahoo live window).
    Saves bundle for repeated live inference.
    """
    merged_path = merged_path or DEFAULT_MERGED
    model_path = model_path or DEFAULT_MODEL_PATH

    if not merged_path.exists():
        raise FileNotFoundError(
            f"Merged history not found: {merged_path}\n"
            "Run merge first or pass --merged-path to an existing CSV."
        )

    train_start, train_end = _training_window()
    print(f"Training live model on historical data")
    print(f"  Source     : {merged_path}")
    print(f"  Train from : {train_start}")
    print(f"  Train to   : {train_end} (excludes last {LIVE_TRAIN['exclude_recent_days']}d)")
    print(f"  Symbols    : {len(LIVE_SYMBOLS)} (BNF + 8 banks + ATM CE/PE)")
    print()

    raw = load_training_slice(merged_path, train_start, train_end)
    return _train_from_raw(raw, model_path, str(merged_path))


def train_kite_model_from_file(
    history_path: Path | None = None,
    model_path: Path | None = None,
    exclude_recent_days: int | None = None,
) -> ModelBundle:
    """Train on downloaded Kite 1m CSV (e.g. history_3y_1min.csv)."""
    history_path = history_path or DEFAULT_KITE_HISTORY
    model_path = model_path or DEFAULT_MODEL_PATH
    exclude = exclude_recent_days if exclude_recent_days is not None else KITE_TRAIN["exclude_recent_days"]

    if not history_path.exists():
        raise FileNotFoundError(
            f"Kite history not found: {history_path}\n"
            "Run: python scripts/fetch_kite_history.py --years 3"
        )

    print("Training on Kite history file")
    print(f"  Source     : {history_path}")
    print(f"  Excludes   : last {exclude} day(s)")
    print()

    raw = pd.read_csv(history_path, parse_dates=["timestamp"])
    cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=exclude)
    raw = raw.loc[raw["timestamp"] < cutoff].copy()
    print(f"  Raw rows   : {len(raw):,}")
    return _train_from_raw(raw, model_path, str(history_path))


def train_combined_model(
    merged_path: Path | None = None,
    kite_history_path: Path | None = None,
    model_path: Path | None = None,
) -> ModelBundle:
    """Train on merged history (old years) + Kite file (recent exchange data)."""
    merged_path = merged_path or DEFAULT_MERGED
    kite_history_path = kite_history_path or DEFAULT_KITE_HISTORY
    model_path = model_path or DEFAULT_MODEL_PATH

    if not kite_history_path.exists():
        raise FileNotFoundError(f"Missing {kite_history_path}")

    kite_raw = pd.read_csv(kite_history_path, parse_dates=["timestamp"])
    kite_start = kite_raw["timestamp"].min()
    print("Training combined merged + Kite history")
    print(f"  Kite from  : {kite_start}")
    print(f"  Merged     : {merged_path} (before {kite_start.date()})")
    print()

    merged_part = pd.DataFrame()
    if merged_path.exists():
        merged_part = load_training_slice(
            merged_path,
            pd.Timestamp("2013-01-01"),
            pd.Timestamp(kite_start),
        )

    parts = [p for p in (merged_part, kite_raw) if not p.empty]
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.sort_values(["symbol", "timestamp"])
    raw = raw.drop_duplicates(subset=["symbol", "timestamp"], keep="last")
    print(f"  Combined raw rows: {len(raw):,}")
    return _train_from_raw(raw, model_path, "merged+kite")


def train_kite_model(
    model_path: Path | None = None,
    days: int | None = None,
) -> ModelBundle:
    """
    Train on real BANKNIFTY FUT + bank data from Kite Connect.
    Uses up to 60 days of 1-minute exchange candles.
    """
    if not kite_configured():
        raise RuntimeError(
            "Kite not configured. Run: python scripts/kite_login.py"
        )

    model_path = model_path or DEFAULT_MODEL_PATH
    use_days = days or KITE_TRAIN["days"]
    exclude = KITE_TRAIN["exclude_recent_days"]

    print("Training live model on Kite Connect data (real BNF FUT)")
    print(f"  Days       : {use_days} (excludes last {exclude}d)")
    print(f"  Symbols    : {len(LIVE_SYMBOLS)} (BNF FUT + 8 banks + CE/PE)")
    print()

    raw, fut_sym = fetch_kite_historical(days=use_days)
    cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=exclude)
    raw = raw.loc[raw["timestamp"] < cutoff].copy()

    print(f"  Contract   : {fut_sym}")
    return _train_from_raw(raw, model_path, "kite-live")


def fetch_live_bars(
    fetch_days: int = 7,
    prefer_kite: bool = True,
    quiet: bool = False,
    cache_ttl: int | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Fetch live 1m panel. Tries Kite first, falls back to Yahoo."""
    if prefer_kite and kite_configured():
        try:
            raw, fut_sym = fetch_kite_live(
                days=min(fetch_days, 60),
                cache_ttl=cache_ttl,
            )
            if not quiet:
                print(f"Data source: Kite Connect ({fut_sym})")
            return raw, "kite", fut_sym
        except Exception as exc:
            if not quiet:
                print(f"Kite fetch failed ({exc}) — falling back to Yahoo")

    if not quiet:
        print("Data source: Yahoo Finance (index proxy)")
    return fetch_live_primary(days=fetch_days), "yahoo", ""


def _latest_feature_row(featured: pd.DataFrame) -> pd.Series:
    """Use the most recent bar with complete feature warmup."""
    required = ["ret_1m", "ret_5m", "vol_15m"]
    valid = featured.dropna(subset=required)
    if valid.empty:
        raise ValueError("Not enough live bars to compute features (need ~15 minutes).")
    return valid.iloc[-1]


def predict_live(
    model_path: Path | None = None,
    confidence: float | None = None,
    fetch_days: int = 7,
    bundle: ModelBundle | None = None,
    quiet: bool = False,
    prefer_kite: bool = True,
    cache_ttl: int | None = None,
) -> LiveSignal:
    """
    Fetch fresh 1m data (Kite FUT if configured, else Yahoo) and predict
    next 2-minute Bank Nifty direction.
    """
    model_path = model_path or DEFAULT_MODEL_PATH
    threshold = confidence or TRADING["confidence_threshold"]

    if bundle is None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"No saved model at {model_path}. Run with --train-live-model first."
            )
        bundle = load_model(model_path)

    raw, data_source, fut_sym = fetch_live_bars(
        fetch_days=fetch_days,
        prefer_kite=prefer_kite,
        quiet=quiet,
        cache_ttl=cache_ttl,
    )
    raw = filter_session(raw)
    panel = build_aligned_panel(raw)
    featured = add_features(panel)

    row = _latest_feature_row(featured)
    ts = pd.Timestamp(row.name)
    one_row = featured.loc[[ts]]

    probs = bundle.predict_proba(one_row[bundle.feature_cols])
    regime_mask = apply_regime_filter(one_row)
    signals = generate_signals(probs, regime_mask, confidence=threshold)

    sig = signals.iloc[0]
    prob = probs.iloc[0]
    close_col = f"{TARGET_SYMBOL}__close"
    bnf_close = float(row[close_col]) if close_col in row.index else float("nan")

    pred_up = int(sig["pred_up"])
    direction = "UP" if pred_up == 1 else "DOWN"
    conf = float(sig["confidence"])
    take = bool(sig["take_trade"])

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S IST")
    bar_str = ts.strftime("%Y-%m-%d %H:%M")
    trade_sym = fut_sym or "BANKNIFTY JUL FUT"

    if take:
        note = (
            f"STRONG setup: {trade_sym} next 2 min — {direction} (confidence {conf:.1%})"
        )
    elif conf >= MONITOR["alert_confidence_threshold"]:
        lean = lean_action_from_signal(pred_up, conf)
        note = (
            f"MODERATE ({conf:.1%}): lean {lean} on {trade_sym} next 2 min"
        )
    else:
        lean = lean_action_from_signal(pred_up, conf)
        reasons = []
        if not bool(sig["regime_ok"]):
            state = sig["regime_pred"] if "regime_pred" in sig.index else "blocked"
            reasons.append(f"regime={state} (need trend/mean_revert)")
        if not bool(sig["models_agree"]):
            reasons.append("models disagree")
        if conf < MONITOR["alert_confidence_threshold"]:
            reasons.append(f"confidence below {MONITOR['alert_confidence_threshold']:.0%}")
        extra = f" ({', '.join(reasons)})" if reasons else ""
        note = f"WEAK lean {lean} {conf:.1%}{extra}"

    lean = lean_action_from_signal(pred_up, conf)
    strength = signal_strength(conf, take)

    opt_meta = _option_metadata(data_source, bnf_close, pred_up, confidence=conf)
    rec_opt = opt_meta.get("recommended_option", "")
    if take and rec_opt:
        note += f" | buy {rec_opt}"
        if opt_meta.get("strike_pick_reason"):
            note += f" ({opt_meta['strike_pick_reason']})"

    return LiveSignal(
        timestamp=ts,
        bar_time_ist=bar_str,
        direction=direction,
        pred_up=pred_up,
        confidence=conf,
        take_trade=take,
        regime_ok=bool(sig["regime_ok"]),
        models_agree=bool(sig["models_agree"]),
        regime_pred=str(sig["regime_pred"]) if "regime_pred" in sig.index else str(
            prob["regime_pred"] if "regime_pred" in prob.index else "unknown"
        ),
        lgbm_prob=float(prob["lgbm_prob"]),
        logit_prob=float(prob["logit_prob"]),
        banknifty_close=bnf_close,
        data_as_of=now_str,
        note=note,
        lean_action=lean,
        strength=strength,
        data_source=data_source,
        fut_symbol=trade_sym,
        option_strike=float(opt_meta.get("strike") or 0),
        option_expiry=str(opt_meta.get("expiry") or ""),
        ce_symbol=str(opt_meta.get("ce_symbol") or ""),
        pe_symbol=str(opt_meta.get("pe_symbol") or ""),
        ce_ltp=float(opt_meta.get("ce_ltp") or 0),
        pe_ltp=float(opt_meta.get("pe_ltp") or 0),
        recommended_option=str(opt_meta.get("recommended_option") or ""),
        option_cost_inr=float(opt_meta.get("option_cost_inr") or 0),
        has_option_data=bool(opt_meta.get("has_option_data")),
        strike_pick_reason=str(opt_meta.get("strike_pick_reason") or ""),
        alternate_strikes=str(opt_meta.get("alternate_strikes") or ""),
        option_oi=float(opt_meta.get("option_oi") or 0),
        option_ltp=float(opt_meta.get("option_ltp") or 0),
        pe_ensemble=float(prob["pe_ensemble"]) if "pe_ensemble" in prob.index else 0.0,
        ce_ensemble=float(prob["ce_ensemble"]) if "ce_ensemble" in prob.index else float(prob["ensemble_prob"]),
        has_pe_model=bool(getattr(bundle, "has_pe_model", False)),
    )


def _strike_budget_inr() -> float:
    caps = PAPER_CAPITALS.get("balances") or []
    if caps:
        return float(caps[0]) * float(PAPER_CAPITALS.get("cash_deploy_frac", 0.80))
    return float(STRIKE_SELECT.get("balance_inr", 5000))


def _option_metadata(
    data_source: str,
    bnf_close: float,
    pred_up: int,
    confidence: float = 0.5,
) -> dict:
    """Pick best CE/PE strike from live chain when Kite is available."""
    if data_source != "kite" or not kite_configured():
        return {"has_option_data": False}
    try:
        from src.strike_selector import pick_best_strike

        return pick_best_strike(
            pred_up,
            confidence,
            spot=bnf_close,
            balance_inr=_strike_budget_inr(),
        )
    except Exception:
        try:
            from src.kite_options import quote_atm_pair

            meta = quote_atm_pair(spot=bnf_close)
            if not meta:
                return {"has_option_data": False}
            meta["has_option_data"] = True
            if pred_up == 1:
                meta["recommended_option"] = meta.get("ce_symbol", "")
                meta["option_cost_inr"] = meta.get("ce_cost") or 0
            else:
                meta["recommended_option"] = meta.get("pe_symbol", "")
                meta["option_cost_inr"] = meta.get("pe_cost") or 0
            meta["strike_pick_reason"] = "ATM fallback"
            return meta
        except Exception:
            return {"has_option_data": False}


def format_live_report(signal: LiveSignal) -> str:
    lines = [
        "=" * 60,
        "BANKNIFTY FNO — LIVE 2-MIN FORWARD SIGNAL (no broker auth)",
        "=" * 60,
        f"Data fetched at     : {signal.data_as_of}",
        f"Data source          : {signal.data_source.upper()}"
        + (f" ({signal.fut_symbol})" if signal.fut_symbol else " (index proxy)"),
        f"Latest bar (IST)    : {signal.bar_time_ist}",
        f"BNF price           : {signal.banknifty_close:,.2f}",
        "",
        f"Predicted direction : {signal.direction} (next 2 minutes)",
        f"Lean action         : {signal.lean_action} ({signal.strength})",
        f"Confidence          : {signal.confidence:.1%}",
        f"CE ensemble (UP)    : {signal.ce_ensemble:.1%}",
        f"PE ensemble (UP)    : {signal.pe_ensemble:.1%}"
        + (" [dual PE model]" if signal.has_pe_model else " [mirrored]"),
        f"LightGBM CE         : {signal.lgbm_prob:.1%}",
        f"Logistic CE         : {signal.logit_prob:.1%}",
        f"Models agree        : {'yes' if signal.models_agree else 'no'}",
        f"Regime              : {signal.regime_pred} "
        f"(OK={'yes' if signal.regime_ok else 'no'})",
        f"Take trade (80%)    : {'YES' if signal.take_trade else 'NO'}",
        "",
    ]
    if signal.has_option_data:
        lines.extend([
            f"Pick strike         : {signal.option_strike:,.0f}",
            f"CE (ATM ref)        : {signal.ce_symbol} @ {signal.ce_ltp:.2f}",
            f"PE (ATM ref)        : {signal.pe_symbol} @ {signal.pe_ltp:.2f}",
            f"BUY THIS            : {signal.recommended_option or 'n/a'} "
            f"@ Rs {signal.option_cost_inr:,.0f}/lot",
            f"Why this strike     : {signal.strike_pick_reason or 'n/a'}",
        ])
        if signal.alternate_strikes:
            lines.append(f"Runners-up          : {signal.alternate_strikes}")
        lines.append("")
    lines.extend([
        signal.note,
        "",
        "Kite Connect (Rs 500/mo): real FUT + CE/PE. Yahoo: banks only (no options).",
        "=" * 60,
    ])
    return "\n".join(lines)
