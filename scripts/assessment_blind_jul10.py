"""
ASSESSMENT — Blind trading day (premise: today is exam day; you do not know it yet).

Rules (user-specified):
1. Exam day = 2026-07-10 (treated as 'today').
2. Market works as usual (1-min replay with real CE/PE tape).
3. Each starting capital is simulated separately.
4. Use all available instruments in the panel: BANKNIFTY_FUT + bank futures +
   India VIX (features) + CE/PE option chain for execution.
5. Orders come ONLY from the production model path
   (predict_proba → generate_signals → take_trade). No Jul-10 hand rules.
6. Train uses data with timestamp STRICTLY < exam day. Exam bars never in fit.

Verdict question: if you only place orders the model issues, do you finish
the day in profit AFTER Zerodha-style charges?
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, FORWARD_BARS, PRIMARY_BANK_SYMBOLS, TRADING
from src.bank_weights import normalize_weights
from src.data_loader import build_aligned_panel
from src.features import add_features, col, feature_columns
from src.models import generate_signals, train_models
from src.regime_filter import apply_regime_filter
from src.zerodha_charges import estimate_round_trip_at_entry, option_leg_charges

LOT = TRADING["lot_size"]
TARGET = "BANKNIFTY_FUT"
DEFAULT_CAPITALS = [1000, 5000, 10000, 50000, 100000, 200000, 300000, 400000, 500000]


@dataclass
class Cfg:
    exam_day: str = "2026-07-10"
    capital: float = 1000.0
    start_hm: str = "09:30"
    end_hm: str = "15:15"
    hold_min: int = 30
    sl_pct: float = 0.18
    tp_pct: float = 0.30
    trail_arm: float = 0.28
    trail_dd: float = 0.05
    max_trades: int = 8
    cooldown_min: int = 15
    buffer: float = 50.0
    max_chg_frac: float = 0.30
    max_lots_cap: int = 50
    quiet: bool = True


@dataclass
class Pos:
    side: str
    sym: str
    strike: float
    entry_t: pd.Timestamp
    entry_px: float
    stop: float
    deadline: pd.Timestamp
    peak: float
    conf: float
    lots: int


@dataclass
class State:
    cash: float
    pos: Pos | None = None
    trades: list = field(default_factory=list)
    n_trades: int = 0
    cool_until: pd.Timestamp | None = None
    orders_seen: int = 0


def hm(s: str) -> int:
    h, m = map(int, s.split(":"))
    return h * 60 + m


def qty(lots: int) -> int:
    return int(lots) * LOT


def best_history_path() -> Path:
    for name in ("history_max_1min.csv", "history_3y_1min.csv", "train_1min.csv"):
        p = DATA_DIR / "kite" / name
        if p.exists():
            return p
    raise FileNotFoundError("No kite history CSV found")


def load_raw(exam_day: str) -> tuple[pd.DataFrame, Path]:
    """Load longest available history; keep lookback + exam day for features."""
    path = best_history_path()
    cut = pd.Timestamp(exam_day)
    # Stream filter by date string first if file is huge
    raw = pd.read_csv(path, parse_dates=["timestamp"])
    # Keep ~90 calendar days before exam for train density + exam day for replay
    start = cut - pd.Timedelta(days=90)
    end = cut + pd.Timedelta(days=1)
    raw = raw[(raw.timestamp >= start) & (raw.timestamp < end)].copy()
    return raw, path


def load_opt(day: str) -> pd.DataFrame:
    p = DATA_DIR / "kite" / "sim" / f"options_{day.replace('-', '')}_1min.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"Missing option tape {p}. Assessment needs CE/PE 1-min for exam day."
        )
    return pd.read_csv(p, parse_dates=["timestamp"])


def premium_band(capital: float) -> tuple[float, float]:
    return 35.0, max(68.0, min(capital * 0.80 / LOT, 900.0))


def pick_option(opt: pd.DataFrame, ts, side: str, cash: float, cfg: Cfg, spot: float):
    """Production-like: closest affordable OTM CE/PE; lots scale with cash."""
    ot = "CE" if side == "BUY" else "PE"
    min_p, max_p = premium_band(cfg.capital)
    sub = opt[(opt.timestamp <= ts) & (opt.option_type == ot)]
    if sub.empty:
        return None
    sl = sub[sub.timestamp == sub.timestamp.max()].copy()
    atm = round(spot / 100) * 100
    if ot == "CE":
        sl = sl[sl.strike >= atm].sort_values("strike")
    else:
        sl = sl[sl.strike <= atm].sort_values("strike", ascending=False)
    cands = []
    for _, r in sl.iterrows():
        px = float(r.close)
        if not (min_p <= px <= max_p):
            continue
        oi = float(r.oi) if pd.notna(r.oi) else 0.0
        if oi < 100:
            continue
        max_lots = 0
        for lots in range(1, cfg.max_lots_cap + 1):
            turn = px * qty(lots)
            chg = estimate_round_trip_at_entry(turn)
            if turn + chg + cfg.buffer > cash:
                break
            if chg > cfg.max_chg_frac * turn and lots == 1:
                break
            max_lots = lots
        if max_lots < 1:
            continue
        dist = abs(float(r.strike) - atm)
        cands.append((dist, -max_lots, r.symbol, float(r.strike), px, max_lots))
    if not cands:
        return None
    cands.sort()
    _, _, sym, strike, px, lots = cands[0]
    turn = px * qty(lots)
    return {
        "sym": sym,
        "strike": strike,
        "px": px,
        "lots": lots,
        "turn": turn,
        "chg": estimate_round_trip_at_entry(turn),
    }


def px_at(opt, sym, ts):
    s = opt[(opt.symbol == sym) & (opt.timestamp <= ts)]
    return float(s.iloc[-1].close) if len(s) else None


def prediction_stats(exam: pd.DataFrame, signals: pd.DataFrame, h: int) -> dict:
    tcol = col(TARGET, "close")
    fwd = exam[tcol].shift(-h)
    ret = (fwd - exam[tcol]) / exam[tcol]
    valid = ret.notna()
    sig = signals.loc[valid]
    ret = ret.loc[valid]
    actual_up = (ret > 0).astype(int)
    pred_up = sig["pred_up"].astype(int)
    hit = pred_up == actual_up
    out = {
        "bars": int(valid.sum()),
        "dir_hit_rate": float(hit.mean()) if valid.any() else float("nan"),
        "pred_up_frac": float((pred_up == 1).mean()) if len(pred_up) else float("nan"),
        "actual_up_frac": float(actual_up.mean()) if len(actual_up) else float("nan"),
        "take_trade_bars": int(sig["take_trade"].sum()),
        "regime_ok_frac": float(sig["regime_ok"].mean()),
        "models_agree_frac": float(sig["models_agree"].mean()),
        "conf_median": float(sig["confidence"].median()),
    }
    if sig["take_trade"].any():
        out["gated_hit_rate"] = float(hit.loc[sig["take_trade"]].mean())
    else:
        out["gated_hit_rate"] = float("nan")
    return out


def simulate_model_orders(
    exam: pd.DataFrame,
    signals: pd.DataFrame,
    opt: pd.DataFrame,
    cfg: Cfg,
) -> State:
    """Execute ONLY when production take_trade is True."""
    tcol = col(TARGET, "close")
    st = State(cash=cfg.capital)
    t0, t1 = hm(cfg.start_hm), hm(cfg.end_hm)
    times = [t for t in exam.index if t0 <= t.hour * 60 + t.minute <= t1]

    for ts in times:
        row = exam.loc[ts]
        spot = float(row[tcol])
        sig = signals.loc[ts]

        if st.pos:
            px = px_at(opt, st.pos.sym, ts) or st.pos.entry_px
            st.pos.peak = max(st.pos.peak, px)
            q = qty(st.pos.lots)
            why = None
            if px <= st.pos.stop:
                why = "sl"
            elif px >= st.pos.entry_px * (1 + cfg.tp_pct):
                why = "tp"
            elif (
                st.pos.peak >= st.pos.entry_px * (1 + cfg.trail_arm)
                and px <= st.pos.peak * (1 - cfg.trail_dd)
            ):
                why = "trail"
            elif ts >= st.pos.deadline:
                why = "time"
            if ts.hour * 60 + ts.minute >= t1:
                why = why or "eod"
            if why:
                buy_to = st.pos.entry_px * q
                sell_to = px * q
                bch = option_leg_charges(buy_to, "BUY").total
                sch = option_leg_charges(sell_to, "SELL").total
                gross = (px - st.pos.entry_px) * q
                net = gross - bch - sch
                st.cash += sell_to - sch
                st.trades.append(
                    {
                        "capital": cfg.capital,
                        "entry": str(st.pos.entry_t),
                        "exit": str(ts),
                        "side": st.pos.side,
                        "sym": st.pos.sym,
                        "strike": st.pos.strike,
                        "lots": st.pos.lots,
                        "entry_px": st.pos.entry_px,
                        "exit_px": px,
                        "conf": round(st.pos.conf, 4),
                        "gross": round(gross, 2),
                        "charges": round(bch + sch, 2),
                        "net": round(net, 2),
                        "why": why,
                        "cash": round(st.cash, 2),
                    }
                )
                if net < 0:
                    st.cool_until = ts + timedelta(minutes=cfg.cooldown_min)
                st.pos = None

        if st.pos or st.n_trades >= cfg.max_trades:
            continue
        if st.cool_until is not None and ts < st.cool_until:
            continue
        if ts.hour * 60 + ts.minute > t1 - 10:
            continue

        # === PRODUCTION ORDER GATE ===
        if not bool(sig.get("take_trade", False)):
            continue
        st.orders_seen += 1
        side = "BUY" if int(sig["signal"]) == 1 else "SELL"
        conf = float(sig["confidence"])

        pk = pick_option(opt, ts, side, st.cash, cfg, spot)
        if not pk:
            continue

        bch = option_leg_charges(pk["turn"], "BUY").total
        st.cash -= pk["turn"] + bch
        st.pos = Pos(
            side=side,
            sym=pk["sym"],
            strike=pk["strike"],
            entry_t=ts,
            entry_px=pk["px"],
            stop=pk["px"] * (1 - cfg.sl_pct),
            deadline=ts + timedelta(minutes=cfg.hold_min),
            peak=pk["px"],
            conf=conf,
            lots=int(pk["lots"]),
        )
        st.n_trades += 1
        if not cfg.quiet:
            print(
                f" ORDER {ts.strftime('%H:%M')} {side} {pk['sym']} x{pk['lots']} "
                f"@{pk['px']:.2f} conf={conf:.0%} cash={st.cash:.0f}"
            )

    if st.pos:
        ts = times[-1]
        px = px_at(opt, st.pos.sym, ts) or st.pos.entry_px
        q = qty(st.pos.lots)
        buy_to = st.pos.entry_px * q
        sell_to = px * q
        bch = option_leg_charges(buy_to, "BUY").total
        sch = option_leg_charges(sell_to, "SELL").total
        gross = (px - st.pos.entry_px) * q
        net = gross - bch - sch
        st.cash += sell_to - sch
        st.trades.append(
            {
                "capital": cfg.capital,
                "entry": str(st.pos.entry_t),
                "exit": str(ts),
                "side": st.pos.side,
                "sym": st.pos.sym,
                "strike": st.pos.strike,
                "lots": st.pos.lots,
                "entry_px": st.pos.entry_px,
                "exit_px": px,
                "conf": round(st.pos.conf, 4),
                "gross": round(gross, 2),
                "charges": round(bch + sch, 2),
                "net": round(net, 2),
                "why": "flat",
                "cash": round(st.cash, 2),
            }
        )
        st.pos = None
    return st


def run_assessment(exam_day: str, capitals: list[float]) -> None:
    print("=" * 72)
    print(f"ASSESSMENT  premise: today = {exam_day}  (no exam-day data in training)")
    print("Orders = production take_trade only  |  P&L after Zerodha-style charges")
    print("=" * 72)

    raw, hist_path = load_raw(exam_day)
    print(f"History file : {hist_path.name}")
    print(f"Symbols      : {sorted(raw.symbol.unique())}")
    opt = load_opt(exam_day)
    print(
        f"Option tape  : {opt.option_type.unique().tolist()}  "
        f"strikes={opt.strike.nunique()}  rows={len(opt):,}"
    )

    panel = build_aligned_panel(raw)
    feat = add_features(panel).dropna(subset=["ret_1m", "ret_5m"])
    feats = feature_columns(feat)
    cut = pd.Timestamp(exam_day)

    train_df = feat.loc[feat.index < cut].copy()
    label = "label_edge_up" if "label_edge_up" in train_df.columns else "label_up"
    train_df = train_df.dropna(subset=[label])
    print(
        f"Train window : {train_df.index.min()} -> {train_df.index.max()}  "
        f"rows={len(train_df):,}  label={label}"
    )
    if train_df.index.max() >= cut:
        raise RuntimeError("TRAIN LEAK")

    print("\nTraining production stack (regime/HMM/meta/CE-PE)...")
    bundle = train_models(train_df, feats, label_col=label)

    exam = feat.loc[feat.index.strftime("%Y-%m-%d") == exam_day].copy()
    if exam.empty:
        raise RuntimeError(f"No exam-day feature rows for {exam_day}")
    for c in bundle.feature_cols:
        if c not in exam.columns:
            exam[c] = 0.0

    probs = bundle.predict_proba(exam[bundle.feature_cols])
    rmask = apply_regime_filter(exam)
    signals = generate_signals(probs, rmask)  # production threshold from config

    pred = prediction_stats(exam, signals, FORWARD_BARS)
    print("\n--- Prediction ability (BNF direction, model horizon) ---")
    print(f"  Bars evaluated     : {pred['bars']}")
    print(f"  Direction hit-rate : {pred['dir_hit_rate']:.1%}")
    print(f"  Pred UP / Actual UP: {pred['pred_up_frac']:.1%} / {pred['actual_up_frac']:.1%}")
    print(f"  take_trade bars    : {pred['take_trade_bars']}")
    print(f"  gated hit-rate     : {pred['gated_hit_rate']}")
    print(f"  regime_ok frac     : {pred['regime_ok_frac']:.1%}")
    print(f"  conf median        : {pred['conf_median']:.3f}")

    rows = []
    all_trades = []
    print("\n--- Trading ability (one capital at a time; model orders only) ---")
    for cap in capitals:
        cfg = Cfg(exam_day=exam_day, capital=float(cap), quiet=True)
        st = simulate_model_orders(exam, signals, opt, cfg)
        tdf = pd.DataFrame(st.trades)
        pnl = st.cash - cap
        net = float(tdf["net"].sum()) if len(tdf) else 0.0
        chg = float(tdf["charges"].sum()) if len(tdf) else 0.0
        wins = int((tdf["net"] > 0).sum()) if len(tdf) else 0
        verdict = (
            "PROFIT"
            if pnl > 0 and len(tdf) > 0
            else ("NO_TRADE" if len(tdf) == 0 else "LOSS")
        )
        rows.append(
            {
                "capital": cap,
                "end_cash": round(st.cash, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(100.0 * pnl / cap, 2),
                "trades": len(tdf),
                "wins": wins,
                "orders_seen": st.orders_seen,
                "charges": round(chg, 2),
                "net_after_charges": round(net, 2),
                "verdict": verdict,
            }
        )
        all_trades.extend(st.trades)
        print(
            f"  Rs{cap:>8,.0f} -> Rs{st.cash:>10,.2f}  "
            f"PnL={pnl:>+10,.2f} ({100*pnl/cap:>+6.1f}%)  "
            f"trades={len(tdf)}  charges={chg:,.2f}  [{verdict}]"
        )

    summary = pd.DataFrame(rows)
    out = Path("output") / "sim" / f"assessment_{exam_day.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "capital_results.csv", index=False)
    if all_trades:
        pd.DataFrame(all_trades).to_csv(out / "trades.csv", index=False)

    # Overall verdict
    any_trade = int(summary["trades"].sum()) > 0
    all_profit = bool((summary["pnl"] > 0).all()) and any_trade
    all_no_trade = bool((summary["trades"] == 0).all())
    if all_no_trade:
        overall = (
            "FAIL — model issued NO take_trade orders on exam day. "
            "Capital unchanged at every starting balance. "
            "Cannot claim post-charge profit capability."
        )
    elif all_profit:
        overall = "PASS — every capital finished profitable after charges on model orders."
    else:
        overall = (
            "FAIL — model orders did not deliver clean post-charge profit "
            "across all starting balances."
        )

    report = "\n".join(
        [
            "=" * 72,
            f"ASSESSMENT REPORT  {exam_day}",
            "=" * 72,
            "Premise: today=exam day; train only on prior data; market as usual.",
            "Instruments: BANKNIFTY_FUT + bank futures features + CE/PE execution tape.",
            "Order source: production generate_signals.take_trade ONLY.",
            "",
            f"Direction hit-rate : {pred['dir_hit_rate']:.1%}  (n={pred['bars']})",
            f"Model orders (bars): {pred['take_trade_bars']}",
            f"Gated hit-rate     : {pred['gated_hit_rate']}",
            "",
            summary.to_string(index=False),
            "",
            f"OVERALL VERDICT: {overall}",
            "=" * 72,
            f"Artifacts: {out}",
        ]
    )
    (out / "ASSESSMENT_REPORT.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-07-10")
    ap.add_argument(
        "--capitals",
        default=",".join(str(c) for c in DEFAULT_CAPITALS),
    )
    args = ap.parse_args()
    capitals = [float(x) for x in args.capitals.split(",") if x.strip()]
    run_assessment(args.day, capitals)


if __name__ == "__main__":
    main()
