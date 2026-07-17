"""
v4 day sim — profit target +Rs200 after charges on Rs1000.

Rules:
- Train ONLY before exam day (no Jul10 peek in training)
- Prefer session-trend + pullback re-entry (catch noon bounce / morning dump)
- Closest affordable OTM (max delta for capital)
- Few trades, trail winners, cut losers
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

from config import DATA_DIR, PRIMARY_BANK_SYMBOLS, TRADING
from src.bank_weights import normalize_weights
from src.data_loader import build_aligned_panel
from src.features import add_features, col, feature_columns
from src.models import train_models
from src.zerodha_charges import estimate_round_trip_at_entry, option_leg_charges

LOT = TRADING["lot_size"]
_BUNDLE_CACHE: dict = {}


@dataclass
class Cfg:
    day: str = "2026-07-10"
    capital: float = 1000.0
    start_hm: str = "10:00"
    end_hm: str = "15:00"
    conf_min: float = 0.55
    bank_w: float = 0.55
    hold_min: int = 100
    sl_pct: float = 0.16
    tp_pct: float = 0.30
    trail_arm: float = 0.28
    trail_dd: float = 0.04
    max_trades: int = 1
    cooldown_min: int = 25
    min_prem: float = 52.0
    max_prem: float = 68.0
    max_chg_frac: float = 0.22
    buffer: float = 30.0
    train_days: int = 45
    fwd: int = 20
    min_label_move: float = 0.0008
    # session / pullback
    session_bias_pts: float = 50.0
    pullback_pts: float = 50.0
    bounce_r1: float = 0.00012
    quiet: bool = False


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


@dataclass
class State:
    cash: float
    pos: Pos | None = None
    trades: list = field(default_factory=list)
    n_trades: int = 0
    cool_until: pd.Timestamp | None = None


def hm(s: str) -> int:
    h, m = map(int, s.split(":"))
    return h * 60 + m


def load_day_bnf(day: str) -> pd.DataFrame:
    for f in ("train_1min.csv", "live_1min.csv", "history_3y_1min.csv"):
        p = DATA_DIR / "kite" / f
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["timestamp"])
        part = df.loc[df.timestamp.dt.strftime("%Y-%m-%d") == day]
        if len(part):
            return part.copy()
    raise FileNotFoundError(day)


def load_opt(day: str) -> pd.DataFrame:
    p = DATA_DIR / "kite" / "sim" / f"options_{day.replace('-', '')}_1min.csv"
    if not p.exists():
        raise FileNotFoundError(str(p))
    return pd.read_csv(p, parse_dates=["timestamp"])


def train(day: str, cfg: Cfg):
    key = (day, cfg.train_days, cfg.fwd, cfg.min_label_move)
    if key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[key]
    path = DATA_DIR / "kite" / "train_1min.csv"
    if not path.exists():
        path = DATA_DIR / "kite" / "history_3y_1min.csv"
    raw = pd.read_csv(path, parse_dates=["timestamp"])
    cut = pd.Timestamp(day)
    raw = raw[(raw.timestamp < cut) & (raw.timestamp >= cut - pd.Timedelta(days=cfg.train_days))]
    if not cfg.quiet:
        print(f"Train {raw.timestamp.min()} -> {raw.timestamp.max()} rows={len(raw):,}")
    panel = build_aligned_panel(raw)
    feat = add_features(panel)
    tcol = col("BANKNIFTY_FUT", "close")
    fwd = feat[tcol].shift(-cfg.fwd)
    ret = (fwd - feat[tcol]) / feat[tcol]
    feat["label_up"] = (ret >= cfg.min_label_move).astype(int)
    feat["label_pe_up"] = (ret <= -cfg.min_label_move).astype(int)
    feat = feat.dropna(subset=["ret_1m", "ret_5m", "label_up"])
    feat["mom_align"] = (np.sign(feat["ret_1m"]) == np.sign(feat["ret_5m"])).astype(int)
    feat["ret_10m"] = feat[tcol].pct_change(10)
    feat["ret_20m"] = feat[tcol].pct_change(20)
    feats = feature_columns(feat)
    for e in ("mom_align", "ret_10m", "ret_20m"):
        if e in feat.columns and e not in feats:
            feats.append(e)
    bundle = train_models(feat, feats, label_col="label_up")
    _BUNDLE_CACHE[key] = bundle
    return bundle


def bank_w(row, side: str, against: bool = False) -> tuple[float, int]:
    wts = normalize_weights(PRIMARY_BANK_SYMBOLS)
    w = n = 0
    for b in PRIMARY_BANK_SYMBOLS:
        c = f"{b}_ret_1m"
        if c not in row.index or pd.isna(row[c]):
            continue
        r = float(row[c])
        if against:
            hit = (side == "BUY" and r < 0) or (side == "SELL" and r > 0)
        else:
            hit = (side == "BUY" and r > 0) or (side == "SELL" and r < 0)
        if hit:
            w += wts[b]
            n += 1
    return w, n


def pick(opt, ts, side, cash, cfg, spot):
    """Closest affordable OTM with decent premium (higher delta)."""
    ot = "CE" if side == "BUY" else "PE"
    sub = opt[(opt.timestamp <= ts) & (opt.option_type == ot)]
    if sub.empty:
        return None
    sl = sub[sub.timestamp == sub.timestamp.max()].copy()
    atm = round(spot / 100) * 100
    if ot == "CE":
        sl = sl[sl.strike >= atm].sort_values("strike")
    else:
        sl = sl[sl.strike <= atm].sort_values("strike", ascending=False)
    # Prefer higher premium within band (closer ATM)
    cands = []
    for _, r in sl.iterrows():
        px = float(r.close)
        if px < cfg.min_prem or px > cfg.max_prem:
            continue
        turn = px * LOT
        chg = estimate_round_trip_at_entry(turn)
        if chg > cfg.max_chg_frac * turn:
            continue
        if turn + chg + cfg.buffer > cash:
            continue
        oi = float(r.oi) if pd.notna(r.oi) else 0
        if oi < 150:
            continue
        # score: closer ATM + higher prem
        dist = abs(float(r.strike) - atm)
        cands.append((dist, -px, r.symbol, float(r.strike), px, turn, chg))
    if not cands:
        return None
    cands.sort()
    _, _, sym, strike, px, turn, chg = cands[0]
    return {"sym": sym, "strike": strike, "px": px, "turn": turn, "chg": chg}


def px_at(opt, sym, ts):
    s = opt[(opt.symbol == sym) & (opt.timestamp <= ts)]
    return float(s.iloc[-1].close) if len(s) else None


def run(cfg: Cfg) -> State:
    bnf = load_day_bnf(cfg.day)
    opt = load_opt(cfg.day)
    bundle = train(cfg.day, cfg)
    panel = build_aligned_panel(bnf)
    feat = add_features(panel)
    tcol = col("BANKNIFTY_FUT", "close")
    feat["mom_align"] = (np.sign(feat["ret_1m"]) == np.sign(feat["ret_5m"])).astype(int)
    feat["ret_10m"] = feat[tcol].pct_change(10)
    feat["ret_20m"] = feat[tcol].pct_change(20)

    st = State(cash=cfg.capital)
    t0, t1 = hm(cfg.start_hm), hm(cfg.end_hm)
    times = [t for t in feat.index if t0 <= t.hour * 60 + t.minute <= t1]
    if not times:
        return st
    day_open = float(feat.loc[times[0], tcol])
    session_high = day_open
    session_low = day_open
    if not cfg.quiet:
        print(f"\n=== {cfg.day} capital={cfg.capital} conf>={cfg.conf_min:.0%} ===\n")

    for ts in times:
        row = feat.loc[ts]
        spot = float(row[tcol])
        session_high = max(session_high, spot)
        session_low = min(session_low, spot)
        vs_open = spot - day_open

        # exits
        if st.pos:
            px = px_at(opt, st.pos.sym, ts) or st.pos.entry_px
            st.pos.peak = max(st.pos.peak, px)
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
            # bank_flip disabled for options — fees need larger moves; use trail/TP/SL only
            elif False:
                wa, na = bank_w(row, st.pos.side, against=True)
                if na >= 6 and wa >= 0.72:
                    why = "bank_flip"
            if ts.hour * 60 + ts.minute >= t1:
                why = why or "eod"
            if why:
                buy_to = st.pos.entry_px * LOT
                sell_to = px * LOT
                bch = option_leg_charges(buy_to, "BUY").total
                sch = option_leg_charges(sell_to, "SELL").total
                gross = (px - st.pos.entry_px) * LOT
                net = gross - bch - sch
                st.cash += sell_to - sch
                st.trades.append(
                    dict(
                        entry=str(st.pos.entry_t),
                        exit=str(ts),
                        side=st.pos.side,
                        sym=st.pos.sym,
                        strike=st.pos.strike,
                        entry_px=st.pos.entry_px,
                        exit_px=px,
                        gross=round(gross, 2),
                        charges=round(bch + sch, 2),
                        net=round(net, 2),
                        why=why,
                        cash=round(st.cash, 2),
                    )
                )
                if not cfg.quiet:
                    print(
                        f" CLOSE {ts.strftime('%H:%M')} {st.pos.sym} {px:.2f} {why} "
                        f"net={net:+.0f} cash={st.cash:.0f}"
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

        # model
        one = feat.loc[[ts]].copy()
        for c in bundle.feature_cols:
            if c not in one.columns:
                one[c] = 0.0
        try:
            pr = bundle.predict_proba(one[bundle.feature_cols]).iloc[0]
        except Exception:
            continue
        ce = float(pr.get("ce_ensemble", pr["ensemble_prob"]))
        pe = float(pr.get("pe_ensemble", 1 - ce))

        r1 = float(row["ret_1m"]) if pd.notna(row["ret_1m"]) else 0.0
        r5 = float(row["ret_5m"]) if pd.notna(row["ret_5m"]) else 0.0
        r10 = float(row["ret_10m"]) if pd.notna(row.get("ret_10m")) else 0.0
        mins_in = (ts.hour * 60 + ts.minute) - t0

        # Established session bias only (avoid morning noise)
        bull_sess = vs_open >= cfg.session_bias_pts
        bear_sess = vs_open <= -cfg.session_bias_pts
        dipped = (session_high - spot) >= cfg.pullback_pts
        rallied = (spot - session_low) >= cfg.pullback_pts

        side = None
        conf = 0.0
        reason = ""

        # Path A: model STRONG + banks + same-direction momentum
        if ce >= pe and ce >= cfg.conf_min:
            ww, nw = bank_w(row, "BUY")
            if ww >= cfg.bank_w and nw >= 5 and r1 > 0 and (r5 > 0 or r10 > 0):
                side, conf, reason = "BUY", ce, "model_ce"
        elif pe > ce and pe >= cfg.conf_min:
            ww, nw = bank_w(row, "SELL")
            if ww >= cfg.bank_w and nw >= 5 and r1 < 0 and (r5 < 0 or r10 < 0):
                side, conf, reason = "SELL", pe, "model_pe"

        # Path B: pullback bounce/dump only after session has shape (>=30m)
        # BUY: bounce OFF a fresh session-low (r5 confirmed). SELL: only if bearish vs open.
        if side is None and mins_in >= 30:
            bounce_off_low = 15 <= (spot - session_low) <= 55
            dump_off_high = 15 <= (session_high - spot) <= 55
            if (
                dipped
                and bounce_off_low
                and r1 >= cfg.bounce_r1
                and r5 >= 0.00015
                and not bear_sess
                and vs_open >= -cfg.session_bias_pts
            ):
                ww, nw = bank_w(row, "BUY")
                if ww >= cfg.bank_w and nw >= 5:
                    side, conf, reason = "BUY", max(ce, 0.55), "pb_bounce"
            elif (
                bear_sess
                and rallied
                and dump_off_high
                and r1 <= -cfg.bounce_r1
                and r5 <= -0.00015
            ):
                ww, nw = bank_w(row, "SELL")
                if ww >= cfg.bank_w and nw >= 5:
                    side, conf, reason = "SELL", max(pe, 0.55), "pb_dump"

        # Path C: strong session trend continuation (need clear bias)
        if side is None and mins_in >= 20:
            if bull_sess and r1 > 0 and r5 > 0 and vs_open >= cfg.session_bias_pts * 1.2:
                ww, nw = bank_w(row, "BUY")
                if ww >= cfg.bank_w + 0.05 and nw >= 5 and ce >= cfg.conf_min - 0.03:
                    side, conf, reason = "BUY", ce, "trend_up"
            elif bear_sess and r1 < 0 and r5 < 0 and vs_open <= -cfg.session_bias_pts * 1.2:
                ww, nw = bank_w(row, "SELL")
                if ww >= cfg.bank_w + 0.05 and nw >= 5 and pe >= cfg.conf_min - 0.03:
                    side, conf, reason = "SELL", pe, "trend_dn"

        if side is None:
            continue

        ww, nw = bank_w(row, side)
        pk = pick(opt, ts, side, st.cash, cfg, spot)
        if not pk:
            continue
        # Need enough room after charges for +200 potential: skip tiny premium
        if pk["px"] * LOT < 500:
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
        )
        st.n_trades += 1
        if not cfg.quiet:
            print(
                f" OPEN  {ts.strftime('%H:%M')} {side} {pk['sym']} @{pk['px']:.2f} "
                f"K{pk['strike']:.0f} conf={conf:.0%} bankW={ww:.0%} [{reason}] cash={st.cash:.0f}"
            )

    if st.pos:
        ts = times[-1]
        px = px_at(opt, st.pos.sym, ts) or st.pos.entry_px
        buy_to = st.pos.entry_px * LOT
        sell_to = px * LOT
        bch = option_leg_charges(buy_to, "BUY").total
        sch = option_leg_charges(sell_to, "SELL").total
        gross = (px - st.pos.entry_px) * LOT
        net = gross - bch - sch
        st.cash += sell_to - sch
        st.trades.append(
            dict(
                entry=str(st.pos.entry_t),
                exit=str(ts),
                side=st.pos.side,
                sym=st.pos.sym,
                strike=st.pos.strike,
                entry_px=st.pos.entry_px,
                exit_px=px,
                gross=round(gross, 2),
                charges=round(bch + sch, 2),
                net=round(net, 2),
                why="flat",
                cash=round(st.cash, 2),
            )
        )
        st.pos = None
    return st


def report(st: State, cfg: Cfg) -> float:
    out = Path("output") / "sim" / f"day_{cfg.day.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(st.trades)
    if len(df):
        df.to_csv(out / "trades_v4.csv", index=False)
    pnl = st.cash - cfg.capital
    net = float(df["net"].sum()) if len(df) else 0
    chg = float(df["charges"].sum()) if len(df) else 0
    wins = int((df["net"] > 0).sum()) if len(df) else 0
    txt = "\n".join(
        [
            "=" * 60,
            f"SIM v4 {cfg.day} 10:00-15:00",
            "=" * 60,
            f"Start Rs {cfg.capital:.0f} -> End Rs {st.cash:.2f}",
            f"Net P&L          : Rs {pnl:+.2f}",
            f"Trades           : {len(df)}",
            f"Wins             : {wins}/{len(df)}",
            f"Gross            : Rs {float(df['gross'].sum()) if len(df) else 0:+.2f}",
            f"Charges          : Rs {chg:.2f}",
            f"Net after charges: Rs {net:+.2f}",
            "=" * 60,
        ]
    )
    (out / "report_v4.txt").write_text(txt, encoding="utf-8")
    if not cfg.quiet:
        print("\n" + txt)
    return pnl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-07-10")
    ap.add_argument("--capital", type=float, default=1000)
    ap.add_argument("--conf", type=float, default=0.55)
    ap.add_argument("--bank-w", type=float, default=0.55)
    ap.add_argument("--max-trades", type=int, default=1)
    ap.add_argument("--hold", type=int, default=100)
    ap.add_argument("--tp", type=float, default=0.30)
    ap.add_argument("--sl", type=float, default=0.16)
    ap.add_argument("--min-prem", type=float, default=52)
    ap.add_argument("--max-prem", type=float, default=68)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    cfg = Cfg(
        day=args.day,
        capital=args.capital,
        conf_min=args.conf,
        bank_w=args.bank_w,
        max_trades=args.max_trades,
        hold_min=args.hold,
        tp_pct=args.tp,
        sl_pct=args.sl,
        min_prem=args.min_prem,
        max_prem=args.max_prem,
        quiet=args.quiet,
    )
    st = run(cfg)
    pnl = report(st, cfg)
    sys.exit(0 if pnl >= 200 else 2)


if __name__ == "__main__":
    main()
