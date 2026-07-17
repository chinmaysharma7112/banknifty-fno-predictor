"""
Blind exam: train full model stack on data BEFORE exam day, evaluate exam day once.

- Train cutoff: strictly timestamp < exam day (default 2026-07-10 → through Jul 9)
- No Path-B/C pullback/trend rules (those were fitted toward Jul 10)
- Entries only from generate_signals (regime + model agree + conf + meta-label)
- Reports: directional hit-rate + ₹1000 option P&L with Zerodha charges

This is NOT a multi-year OOS proof — it is a single-day blind replay of the stack.
"""

from __future__ import annotations

import argparse
import sys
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


@dataclass
class Cfg:
    exam_day: str = "2026-07-10"
    capital: float = 1000.0
    start_hm: str = "10:00"
    end_hm: str = "15:00"
    train_lookback_days: int = 55
    # option execution (economics; entries still model-gated)
    hold_min: int = 30
    sl_pct: float = 0.18
    tp_pct: float = 0.30
    trail_arm: float = 0.28
    trail_dd: float = 0.05
    max_trades: int = 4
    cooldown_min: int = 20
    min_prem: float = 40.0
    max_prem: float = 68.0  # overridden per capital in premium_band()
    max_chg_frac: float = 0.25
    buffer: float = 50.0
    # require bank agreement on top of model (production-like; not Jul10-fitted)
    min_bank_w: float = 0.50
    min_banks: int = 5
    quiet: bool = False
    max_lots_cap: int = 50  # hard safety cap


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
    pred_up: int
    lots: int = 1


@dataclass
class State:
    cash: float
    pos: Pos | None = None
    trades: list = field(default_factory=list)
    n_trades: int = 0
    cool_until: pd.Timestamp | None = None


def premium_band(capital: float) -> tuple[float, float]:
    """Wider/higher premium allowed as capital grows (nearer ATM)."""
    min_p = 40.0
    # ~80% of capital can sit in premium for 1 lot; also allow multi-lot near ATM
    max_p = max(68.0, min(capital * 0.80 / LOT, 900.0))
    return min_p, max_p


def qty(lots: int) -> int:
    return int(lots) * LOT


def hm(s: str) -> int:
    h, m = map(int, s.split(":"))
    return h * 60 + m


def load_raw(exam_day: str, lookback_days: int) -> pd.DataFrame:
    path = DATA_DIR / "kite" / "train_1min.csv"
    if not path.exists():
        path = DATA_DIR / "kite" / "history_3y_1min.csv"
    raw = pd.read_csv(path, parse_dates=["timestamp"])
    cut = pd.Timestamp(exam_day)
    # Include exam day bars for feature continuity; train mask applied later
    start = cut - pd.Timedelta(days=lookback_days)
    end = cut + pd.Timedelta(days=1)
    return raw[(raw.timestamp >= start) & (raw.timestamp < end)].copy()


def load_opt(day: str) -> pd.DataFrame:
    p = DATA_DIR / "kite" / "sim" / f"options_{day.replace('-', '')}_1min.csv"
    if not p.exists():
        raise FileNotFoundError(str(p))
    return pd.read_csv(p, parse_dates=["timestamp"])


def bank_w(row, side: str) -> tuple[float, int]:
    wts = normalize_weights(PRIMARY_BANK_SYMBOLS)
    w = n = 0
    for b in PRIMARY_BANK_SYMBOLS:
        c = f"{b}_ret_1m"
        if c not in row.index or pd.isna(row[c]):
            continue
        r = float(row[c])
        hit = (side == "BUY" and r > 0) or (side == "SELL" and r < 0)
        if hit:
            w += wts[b]
            n += 1
    return w, n


def pick(opt, ts, side, cash, cfg, spot):
    """Closest affordable OTM; scale lots to capital. Prefer nearer ATM."""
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
        if px < min_p or px > max_p:
            continue
        oi = float(r.oi) if pd.notna(r.oi) else 0
        if oi < 150:
            continue
        # Max lots that fit cash after est. RT charges + buffer
        # Brokerage is per order; estimate RT on full turnover for conservative fit
        max_lots = 0
        for lots in range(1, cfg.max_lots_cap + 1):
            turn = px * qty(lots)
            chg = estimate_round_trip_at_entry(turn)
            if chg > cfg.max_chg_frac * turn and lots == 1:
                break
            if turn + chg + cfg.buffer > cash:
                break
            max_lots = lots
        if max_lots < 1:
            continue
        # Use as many lots as fit (capital deployment), prefer closer ATM
        dist = abs(float(r.strike) - atm)
        turn1 = px * LOT
        cands.append((dist, -max_lots, -px, r.symbol, float(r.strike), px, max_lots, turn1))
    if not cands:
        return None
    cands.sort()
    dist, _, _, sym, strike, px, lots, _ = cands[0]
    turn = px * qty(lots)
    chg = estimate_round_trip_at_entry(turn)
    return {
        "sym": sym,
        "strike": strike,
        "px": px,
        "lots": lots,
        "qty": qty(lots),
        "turn": turn,
        "chg": chg,
        "dist": dist,
    }


def px_at(opt, sym, ts):
    s = opt[(opt.symbol == sym) & (opt.timestamp <= ts)]
    return float(s.iloc[-1].close) if len(s) else None


def directional_report(feat: pd.DataFrame, signals: pd.DataFrame, exam_day: str, h: int) -> dict:
    """Hit-rate of model direction vs realized BNF move over FORWARD_BARS."""
    tcol = col(TARGET, "close")
    day = feat.loc[feat.index.strftime("%Y-%m-%d") == exam_day].copy()
    sig = signals.reindex(day.index)
    fwd = day[tcol].shift(-h)
    ret = (fwd - day[tcol]) / day[tcol]
    valid = ret.notna() & sig["pred_up"].notna()
    day = day.loc[valid]
    sig = sig.loc[valid]
    ret = ret.loc[valid]
    actual_up = (ret > 0).astype(int)
    pred_up = sig["pred_up"].astype(int)
    hit = pred_up == actual_up

    out = {
        "bars": int(len(day)),
        "fwd_bars": h,
        "dir_hit_rate": float(hit.mean()) if len(hit) else float("nan"),
        "pred_up_frac": float((pred_up == 1).mean()) if len(pred_up) else float("nan"),
        "actual_up_frac": float(actual_up.mean()) if len(actual_up) else float("nan"),
    }
    gated = sig["take_trade"].astype(bool)
    if gated.any():
        out["gated_bars"] = int(gated.sum())
        out["gated_hit_rate"] = float(hit.loc[gated].mean())
        out["gated_mean_conf"] = float(sig.loc[gated, "confidence"].mean())
    else:
        out["gated_bars"] = 0
        out["gated_hit_rate"] = float("nan")
        out["gated_mean_conf"] = float("nan")

    # strong conf only (max(ce,pe) >= 0.55) — diagnostic, not a trade gate
    strong = sig["confidence"] >= 0.55
    if strong.any():
        out["strong_bars"] = int(strong.sum())
        out["strong_hit_rate"] = float(hit.loc[strong].mean())
    else:
        out["strong_bars"] = 0
        out["strong_hit_rate"] = float("nan")
    return out


def entry_ok(sig: pd.Series, mode: str) -> tuple[bool, str | None, float, int]:
    """
    mode=production: full generate_signals take_trade
    mode=direction: follow CE vs PE argmax when models_agree (skip regime/meta strangulation)
    """
    pred_up = int(sig["pred_up"])
    side = "BUY" if pred_up == 1 else "SELL"
    conf = float(sig["confidence"])
    if mode == "production":
        if not bool(sig.get("take_trade", False)):
            return False, None, conf, pred_up
        return True, side, conf, pred_up
    # direction mode — still require base model agreement
    if not bool(sig.get("models_agree", True)):
        return False, None, conf, pred_up
    # relative edge: prefer clearer CE/PE gap
    ce = float(sig.get("ce_ensemble", conf if pred_up == 1 else 1 - conf))
    pe = float(sig.get("pe_ensemble", 1 - ce))
    gap = abs(ce - pe)
    if gap < 0.01:
        return False, None, conf, pred_up
    return True, side, max(ce, pe), pred_up


def simulate_options(
    exam: pd.DataFrame,
    signals: pd.DataFrame,
    opt: pd.DataFrame,
    cfg: Cfg,
    mode: str,
) -> State:
    tcol = col(TARGET, "close")
    st = State(cash=cfg.capital)
    t0, t1 = hm(cfg.start_hm), hm(cfg.end_hm)
    times = [t for t in exam.index if t0 <= t.hour * 60 + t.minute <= t1]
    if not cfg.quiet:
        print(f"=== Option sim mode={mode} capital=Rs{cfg.capital:.0f} ===\n")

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
            elif st.pos.peak >= st.pos.entry_px * (1 + cfg.trail_arm) and px <= st.pos.peak * (
                1 - cfg.trail_dd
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
                    dict(
                        mode=mode,
                        capital=cfg.capital,
                        entry=str(st.pos.entry_t),
                        exit=str(ts),
                        side=st.pos.side,
                        sym=st.pos.sym,
                        strike=st.pos.strike,
                        lots=st.pos.lots,
                        entry_px=st.pos.entry_px,
                        exit_px=px,
                        conf=round(st.pos.conf, 4),
                        pred_up=st.pos.pred_up,
                        gross=round(gross, 2),
                        charges=round(bch + sch, 2),
                        net=round(net, 2),
                        why=why,
                        cash=round(st.cash, 2),
                    )
                )
                if not cfg.quiet:
                    print(
                        f" CLOSE {ts.strftime('%H:%M')} {st.pos.sym} x{st.pos.lots} "
                        f"{px:.2f} {why} net={net:+.0f} cash={st.cash:.0f}"
                    )
                if net < 0:
                    st.cool_until = ts + timedelta(minutes=cfg.cooldown_min)
                st.pos = None

        if st.pos or st.n_trades >= cfg.max_trades:
            continue
        if st.cool_until is not None and ts < st.cool_until:
            continue
        if ts.hour * 60 + ts.minute > t1 - 15:
            continue

        ok, side, conf, pred_up = entry_ok(sig, mode)
        if not ok or side is None:
            continue
        ww, nw = bank_w(row, side)
        if ww < cfg.min_bank_w or nw < cfg.min_banks:
            continue

        pk = pick(opt, ts, side, st.cash, cfg, spot)
        if not pk or pk["turn"] < 500:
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
            pred_up=pred_up,
            lots=int(pk["lots"]),
        )
        st.n_trades += 1
        if not cfg.quiet:
            print(
                f" OPEN  {ts.strftime('%H:%M')} {side} {pk['sym']} x{pk['lots']} "
                f"@{pk['px']:.2f} K{pk['strike']:.0f} conf={conf:.0%} "
                f"bankW={ww:.0%} [{mode}] cash={st.cash:.0f}"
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
            dict(
                mode=mode,
                capital=cfg.capital,
                entry=str(st.pos.entry_t),
                exit=str(ts),
                side=st.pos.side,
                sym=st.pos.sym,
                strike=st.pos.strike,
                lots=st.pos.lots,
                entry_px=st.pos.entry_px,
                exit_px=px,
                conf=round(st.pos.conf, 4),
                pred_up=st.pos.pred_up,
                gross=round(gross, 2),
                charges=round(bch + sch, 2),
                net=round(net, 2),
                why="flat",
                cash=round(st.cash, 2),
            )
        )
        st.pos = None
    return st


def train_and_signals(cfg: Cfg):
    """Train once (< exam day); return exam features + signals + pred stats + options."""
    print(f"Blind exam day={cfg.exam_day}  train_cutoff=<{cfg.exam_day}")
    raw = load_raw(cfg.exam_day, cfg.train_lookback_days)
    panel = build_aligned_panel(raw)
    feat = add_features(panel)
    feat = feat.dropna(subset=["ret_1m", "ret_5m"])
    feats = feature_columns(feat)

    cut = pd.Timestamp(cfg.exam_day)
    train_df = feat.loc[feat.index < cut].copy()
    label = "label_edge_up" if "label_edge_up" in train_df.columns else "label_up"
    train_df = train_df.dropna(subset=[label])
    print(
        f"Train {train_df.index.min()} -> {train_df.index.max()}  "
        f"rows={len(train_df):,}  label={label}"
    )
    assert train_df.index.max() < cut, "TRAIN LEAK: train includes exam day"

    bundle = train_models(train_df, feats, label_col=label)

    exam = feat.loc[feat.index.strftime("%Y-%m-%d") == cfg.exam_day].copy()
    if exam.empty:
        raise RuntimeError(f"No feature rows for {cfg.exam_day}")
    for c in bundle.feature_cols:
        if c not in exam.columns:
            exam[c] = 0.0

    probs = bundle.predict_proba(exam[bundle.feature_cols])
    try:
        rmask = apply_regime_filter(exam)
    except Exception:
        rmask = pd.Series(True, index=exam.index)
    signals = generate_signals(probs, rmask)

    pred = directional_report(feat, signals, cfg.exam_day, FORWARD_BARS)
    pred["regime_ok_frac"] = float(signals["regime_ok"].mean())
    pred["models_agree_frac"] = float(signals["models_agree"].mean())
    pred["conf_median"] = float(signals["confidence"].median())
    pred["conf_p95"] = float(signals["confidence"].quantile(0.95))
    print(
        f"\n--- Prediction quality on {cfg.exam_day} (horizon={FORWARD_BARS} bars) ---\n"
        f"  All bars hit-rate     : {pred['dir_hit_rate']:.1%}  (n={pred['bars']})\n"
        f"  Gated take_trade hit  : {pred['gated_hit_rate']}\n"
        f"  Gated bars            : {pred['gated_bars']}\n"
        f"  Strong conf>=55% hit  : {pred['strong_hit_rate']}  (n={pred['strong_bars']})\n"
        f"  Pred UP frac / actual : {pred['pred_up_frac']:.1%} / {pred['actual_up_frac']:.1%}\n"
        f"  regime_ok frac        : {pred['regime_ok_frac']:.1%}\n"
        f"  conf median / p95     : {pred['conf_median']:.3f} / {pred['conf_p95']:.3f}\n"
    )
    opt = load_opt(cfg.exam_day)
    return exam, signals, pred, opt


def run_capital_sweep(
    cfg: Cfg,
    capitals: list[float],
    modes: tuple[str, ...] = ("production", "direction"),
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    exam, signals, pred, opt = train_and_signals(cfg)
    rows = []
    all_trades = []
    for cap in capitals:
        for mode in modes:
            c = Cfg(**{**cfg.__dict__, "capital": float(cap), "quiet": True})
            st = simulate_options(exam, signals, opt, c, mode=mode)
            tdf = pd.DataFrame(st.trades)
            net = float(tdf["net"].sum()) if len(tdf) else 0.0
            chg = float(tdf["charges"].sum()) if len(tdf) else 0.0
            wins = int((tdf["net"] > 0).sum()) if len(tdf) else 0
            lots_max = int(tdf["lots"].max()) if len(tdf) and "lots" in tdf.columns else 0
            rows.append(
                {
                    "capital": cap,
                    "mode": mode,
                    "end_cash": round(st.cash, 2),
                    "pnl": round(st.cash - cap, 2),
                    "pnl_pct": round(100.0 * (st.cash - cap) / cap, 2),
                    "trades": len(tdf),
                    "wins": wins,
                    "gross": round(net + chg, 2),
                    "charges": round(chg, 2),
                    "net": round(net, 2),
                    "max_lots": lots_max,
                }
            )
            all_trades.extend(st.trades)
            print(
                f"  Rs{cap:>7,.0f} [{mode:10s}] pnl={st.cash - cap:+8.0f} "
                f"({100*(st.cash-cap)/cap:+6.1f}%) trades={len(tdf)} maxLots={lots_max}"
            )
    summary = pd.DataFrame(rows)
    return pred, summary, pd.DataFrame(all_trades)


def write_sweep_report(
    pred: dict, summary: pd.DataFrame, trades: pd.DataFrame, cfg: Cfg
) -> Path:
    out = Path("output") / "sim" / f"blind_{cfg.exam_day.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "capital_sweep.csv", index=False)
    if len(trades):
        trades.to_csv(out / "trades_blind_sweep.csv", index=False)

    gated_hit = pred.get("gated_hit_rate")
    gated_hit_s = f"{gated_hit:.1%}" if gated_hit == gated_hit else "n/a"
    strong_hit = pred.get("strong_hit_rate")
    strong_hit_s = f"{strong_hit:.1%}" if strong_hit == strong_hit else "n/a"

    lines = [
        "=" * 72,
        f"BLIND CAPITAL SWEEP  {cfg.exam_day}  (train < {cfg.exam_day})",
        "=" * 72,
        "Train leak check : PASS",
        "Lots scale with capital; nearer-ATM premiums unlocked at higher balances.",
        "",
        f"--- Direction (BNF, FORWARD_BARS={pred['fwd_bars']}) ---",
        f"All-bar hit-rate : {pred['dir_hit_rate']:.1%}  (n={pred['bars']})",
        f"Gated take_trade : {gated_hit_s}  (n={pred['gated_bars']})",
        f"Strong conf>=55% : {strong_hit_s}  (n={pred['strong_bars']})",
        f"regime_ok frac   : {pred.get('regime_ok_frac', float('nan')):.1%}",
        "",
        f"{'Capital':>10} {'Mode':>12} {'End':>12} {'PnL':>10} {'PnL%':>8} "
        f"{'Trades':>7} {'Wins':>5} {'MaxLots':>8} {'Charges':>10}",
        "-" * 72,
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"{r['capital']:>10,.0f} {r['mode']:>12} {r['end_cash']:>12,.2f} "
            f"{r['pnl']:>+10,.2f} {r['pnl_pct']:>+7.1f}% {int(r['trades']):>7} "
            f"{int(r['wins']):>5} {int(r['max_lots']):>8} {r['charges']:>10,.2f}"
        )
    lines += [
        "-" * 72,
        "production = full generate_signals (regime+agree+conf+meta)",
        "direction  = CE/PE argmax + models_agree + bank filter",
        "=" * 72,
        "Single-day blind replay — not multi-year proof.",
    ]
    txt = "\n".join(lines)
    (out / "report_capital_sweep.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    return out


def run_blind(cfg: Cfg) -> tuple[dict, dict, pd.DataFrame]:
    """Single-capital run (backward compatible)."""
    exam, signals, pred, opt = train_and_signals(cfg)
    results = {}
    all_trades = []
    for mode in ("production", "direction"):
        st = simulate_options(exam, signals, opt, cfg, mode=mode)
        results[mode] = st
        all_trades.extend(st.trades)
        print(
            f"  [{mode}] end=Rs{st.cash:.2f} pnl={st.cash - cfg.capital:+.2f} "
            f"trades={len(st.trades)}\n"
        )
    return results, pred, pd.DataFrame(all_trades)


def write_report(results: dict, pred: dict, trades: pd.DataFrame, cfg: Cfg) -> Path:
    out = Path("output") / "sim" / f"blind_{cfg.exam_day.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    if len(trades):
        trades.to_csv(out / "trades_blind.csv", index=False)

    gated_hit = pred.get("gated_hit_rate")
    gated_hit_s = f"{gated_hit:.1%}" if gated_hit == gated_hit else "n/a"
    strong_hit = pred.get("strong_hit_rate")
    strong_hit_s = f"{strong_hit:.1%}" if strong_hit == strong_hit else "n/a"

    lines = [
        "=" * 64,
        f"BLIND MODEL EXAM  {cfg.exam_day}  (train < {cfg.exam_day})",
        "=" * 64,
        "Train leak check   : PASS (max train ts < exam day)",
        "No Jul10-fitted pullback/trend entry paths.",
        "",
        f"--- Direction (BNF, FORWARD_BARS={pred['fwd_bars']}) ---",
        f"All-bar hit-rate   : {pred['dir_hit_rate']:.1%}  (n={pred['bars']})",
        f"Gated take_trade   : {gated_hit_s}  (n={pred['gated_bars']})",
        f"Strong conf>=55%   : {strong_hit_s}  (n={pred['strong_bars']})",
        f"Pred UP / Actual UP: {pred['pred_up_frac']:.1%} / {pred['actual_up_frac']:.1%}",
        f"regime_ok frac     : {pred.get('regime_ok_frac', float('nan')):.1%}",
        f"conf median / p95  : {pred.get('conf_median', float('nan')):.3f} / {pred.get('conf_p95', float('nan')):.3f}",
        "",
        f"--- Rs{cfg.capital:.0f} option sims ---",
    ]
    for mode, st in results.items():
        tdf = pd.DataFrame(st.trades) if st.trades else pd.DataFrame()
        pnl = st.cash - cfg.capital
        net = float(tdf["net"].sum()) if len(tdf) else 0.0
        chg = float(tdf["charges"].sum()) if len(tdf) else 0.0
        wins = int((tdf["net"] > 0).sum()) if len(tdf) else 0
        lines += [
            f"[{mode}]",
            f"  Start -> End     : Rs {cfg.capital:.0f} -> Rs {st.cash:.2f}",
            f"  Net P&L          : Rs {pnl:+.2f}",
            f"  Trades / Wins    : {len(tdf)} / {wins}",
            f"  Gross / Charges  : Rs {net + chg:+.2f} / Rs {chg:.2f}",
            f"  Net after charges: Rs {net:+.2f}",
            "",
        ]
    lines += [
        "production = full generate_signals (regime+agree+conf+meta)",
        "direction  = CE/PE argmax + models_agree + bank filter (no regime/meta block)",
        "=" * 64,
    ]
    txt = "\n".join(lines)
    (out / "report_blind.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind Jul-10 model exam / capital sweep")
    ap.add_argument("--day", default="2026-07-10")
    ap.add_argument("--capital", type=float, default=None, help="Single capital run")
    ap.add_argument(
        "--capitals",
        default="1000,5000,10000,50000,100000,200000,300000,400000,500000",
        help="Comma-separated capital sweep (ignored if --capital set)",
    )
    ap.add_argument("--max-trades", type=int, default=4)
    ap.add_argument("--hold", type=int, default=30)
    args = ap.parse_args()
    cfg = Cfg(
        exam_day=args.day,
        max_trades=args.max_trades,
        hold_min=args.hold,
        quiet=True,
    )
    if args.capital is not None:
        cfg.capital = float(args.capital)
        cfg.quiet = False
        results, pred, trades = run_blind(cfg)
        write_report(results, pred, trades, cfg)
    else:
        capitals = [float(x.strip()) for x in args.capitals.split(",") if x.strip()]
        pred, summary, trades = run_capital_sweep(cfg, capitals)
        write_sweep_report(pred, summary, trades, cfg)


if __name__ == "__main__":
    main()
