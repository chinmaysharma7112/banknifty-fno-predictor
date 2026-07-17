#!/usr/bin/env python3
"""
Blind single-day exam for banknifty-sec-predictor policy shell.

IMPORTANT DATA LIMIT:
  Kite has no multi-year second CE/PE history. This replay uses 1-min BNF/bank
  bars as a *proxy*: horizons 2/5/10/20/30 mean *minutes*, not seconds.
  Jul-10 option premiums come from the fno project's options_20260710_1min.csv.

Rules (same blind protocol as prior day/min exams):
  - Warm-up / hit-rate weights: timestamps strictly < exam day
  - Exam day: 2026-07-10, starting capital Rs 1000
  - Paper CE/PE + Zerodha-style charges; max 1 position
  - Sticky policy: stop 10%, TP 15%, 2-bar conflict vs 5+ support HOLD
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    BANK_NSE_SYMBOLS,
    BANK_WEIGHTS,
    BREADTH_RET_THRESHOLD,
    COOLDOWN_AFTER_STOP_SEC,
    DAILY_LOSS_BREAKER_PCT,
    ENTRY_HORIZONS_SEC,
    MAX_TRADES_PER_DAY,
    MIN_ENTRY_CONSENSUS,
    MIN_OI,
    STOP_LOSS_PCT,
    TAKE_PROFIT_PCT,
)
from src.charges import option_leg_charges  # noqa: E402
from src.signals_sec import HorizonVote, longer_consensus, count_direction  # noqa: E402
from src.weights import HorizonWeightTracker  # noqa: E402

FNO_DATA = Path(__file__).resolve().parents[3] / "data" / "kite"
# Match prior Rs1000 blind exams (tape lot_size column is 30; prior sims used 15)
LOT = 15
HORIZONS = (2, 5, 10, 20, 30)
STICKY = (5, 10, 20, 30)
ENTRY = ENTRY_HORIZONS_SEC  # 10,20,30


@dataclass
class Pos:
    side: str  # CE / PE
    sym: str
    strike: float
    entry_t: pd.Timestamp
    entry_px: float
    lots: int
    qty: int


@dataclass
class Sim:
    cash: float
    pos: Pos | None = None
    trades: list = field(default_factory=list)
    n_trades: int = 0
    cool_until: pd.Timestamp | None = None
    day_pnl: float = 0.0


def load_fut_banks(exam_day: str, lookback_days: int = 20) -> pd.DataFrame:
    path = FNO_DATA / "train_1min.csv"
    if not path.exists():
        path = FNO_DATA / "history_max_1min.csv"
    print(f"Loading {path} ...")
    cut = pd.Timestamp(exam_day)
    start = cut - pd.Timedelta(days=lookback_days)
    end = cut + pd.Timedelta(days=1)
    chunks = []
    for chunk in pd.read_csv(path, parse_dates=["timestamp"], chunksize=300_000):
        m = (chunk["timestamp"] >= start) & (chunk["timestamp"] < end)
        part = chunk.loc[m]
        if len(part):
            chunks.append(part)
        if chunk["timestamp"].min() >= end:
            break
    raw = pd.concat(chunks, ignore_index=True)
    # expect long format: timestamp, symbol, close (or similar)
    cols = {c.lower(): c for c in raw.columns}
    ts_c = cols.get("timestamp", "timestamp")
    sym_c = cols.get("symbol", "symbol")
    px_c = cols.get("close", "close")
    raw = raw.rename(columns={ts_c: "timestamp", sym_c: "symbol", px_c: "close"})
    print(f"  raw rows={len(raw):,}  {raw.timestamp.min()} -> {raw.timestamp.max()}")
    return raw


def pivot_closes(raw: pd.DataFrame) -> pd.DataFrame:
    """Wide panel: timestamp x symbol closes. Map bank names."""
    # fno uses HDFCBANK_FUT etc; sec uses HDFCBANK
    df = raw.copy()
    df["symbol"] = df["symbol"].astype(str)
    # keep BNF + banks
    keep = set()
    rename = {}
    for s in df["symbol"].unique():
        if "BANKNIFTY" in s and "FUT" in s.replace(" ", ""):
            rename[s] = "BANKNIFTY"
            keep.add(s)
        elif s.endswith("_FUT") and s.replace("_FUT", "") in BANK_NSE_SYMBOLS:
            rename[s] = s.replace("_FUT", "")
            keep.add(s)
        elif s in BANK_NSE_SYMBOLS:
            rename[s] = s
            keep.add(s)
        elif s == "BANKNIFTY_FUT":
            rename[s] = "BANKNIFTY"
            keep.add(s)
    sub = df[df["symbol"].isin(keep)].copy()
    sub["symbol"] = sub["symbol"].map(rename)
    wide = sub.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last")
    wide = wide.sort_index()
    return wide


def load_opt(exam_day: str) -> pd.DataFrame:
    p = FNO_DATA / "sim" / f"options_{exam_day.replace('-', '')}_1min.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    opt = pd.read_csv(p, parse_dates=["timestamp"])
    print(f"Options {p.name}: {len(opt):,} rows")
    return opt


def ret_bars(series: pd.Series, n: int) -> float | None:
    if len(series) <= n:
        return None
    a, b = float(series.iloc[-n - 1]), float(series.iloc[-1])
    if a <= 0:
        return None
    return (b / a) - 1.0


def breadth_at(wide: pd.DataFrame, ts: pd.Timestamp, n: int) -> tuple[float, str]:
    score = 0.0
    wsum = 0.0
    hist = wide.loc[:ts]
    for sym, w in BANK_WEIGHTS.items():
        if sym not in hist.columns:
            continue
        r = ret_bars(hist[sym].dropna(), n)
        if r is None:
            continue
        wsum += w
        if r > BREADTH_RET_THRESHOLD:
            score += w
        elif r < -BREADTH_RET_THRESHOLD:
            score -= w
    if wsum > 0:
        score /= wsum
    if score > 0.15:
        return score, "BUY"
    if score < -0.15:
        return score, "SELL"
    return score, "FLAT"


def vote_at(wide: pd.DataFrame, ts: pd.Timestamp) -> dict[int, HorizonVote]:
    hist = wide.loc[:ts]
    bnf = hist["BANKNIFTY"].dropna() if "BANKNIFTY" in hist.columns else pd.Series(dtype=float)
    out: dict[int, HorizonVote] = {}
    for h in HORIZONS:
        r = ret_bars(bnf, h)
        br_score, br_dir = breadth_at(wide, ts, h)
        if r is None:
            out[h] = HorizonVote(h, "FLAT", None, br_score)
            continue
        thr = 0.00005
        if r > thr:
            fut = "BUY"
        elif r < -thr:
            fut = "SELL"
        else:
            fut = "FLAT"
        if fut == "FLAT":
            vote = "FLAT"
        elif fut == "BUY" and br_dir == "SELL":
            vote = "FLAT"
        elif fut == "SELL" and br_dir == "BUY":
            vote = "FLAT"
        elif fut == br_dir:
            vote = fut
        elif br_dir == "FLAT":
            vote = fut if h >= 10 else "FLAT"
        else:
            vote = "FLAT"
        out[h] = HorizonVote(h, vote, r, br_score)
    return out


def pick_option(opt: pd.DataFrame, ts: pd.Timestamp, side: str, cash: float, spot: float):
    ot = "CE" if side == "CE" else "PE"
    sub = opt[(opt.timestamp <= ts) & (opt.option_type == ot)]
    if sub.empty:
        return None
    sl = sub[sub.timestamp == sub.timestamp.max()].copy()
    atm = round(spot / 100) * 100
    if ot == "CE":
        sl = sl[sl.strike >= atm - 100].sort_values("strike")
    else:
        sl = sl[sl.strike <= atm + 100].sort_values("strike", ascending=False)
    best = None
    for _, r in sl.iterrows():
        px = float(r.close)
        oi = float(r.oi) if pd.notna(r.oi) else 0
        if px < 10 or px > cash / LOT:
            continue
        if oi < MIN_OI:
            continue
        ask = float(r.ask) if pd.notna(r.ask) and r.ask > 0 else px
        bid = float(r.bid) if pd.notna(r.bid) and r.bid > 0 else px
        mid = (ask + bid) / 2 if ask > 0 and bid > 0 else px
        spread = abs(ask - bid) / mid if mid > 0 else 0
        if spread > 0.08:
            continue
        turn = ask * LOT
        chg = option_leg_charges(turn, "BUY").total + option_leg_charges(turn, "SELL").total
        if turn + chg + 30 > cash:
            continue
        dist = abs(float(r.strike) - atm)
        cand = (dist, ask, r.symbol, float(r.strike), ask, bid)
        if best is None or cand < best[:2] + best[2:]:
            best = cand
    if best is None:
        return None
    dist, ask, sym, strike, entry, bid = best
    return {"sym": sym, "strike": strike, "px": entry, "bid": bid, "lots": 1, "qty": LOT}


def px_at(opt: pd.DataFrame, sym: str, ts: pd.Timestamp) -> float | None:
    s = opt[(opt.symbol == sym) & (opt.timestamp <= ts)]
    if s.empty:
        return None
    row = s.iloc[-1]
    # mark with bid when exiting
    bid = float(row.bid) if pd.notna(row.bid) and row.bid > 0 else float(row.close)
    return bid


def simulate(wide: pd.DataFrame, opt: pd.DataFrame, exam_day: str, capital: float) -> Sim:
    day = wide.loc[wide.index.strftime("%Y-%m-%d") == exam_day]
    if day.empty:
        raise RuntimeError(f"No BNF bars on {exam_day}")
    st = Sim(cash=capital)
    tracker = HorizonWeightTracker()
    # warm weights on pre-exam only
    pre = wide.loc[wide.index < pd.Timestamp(exam_day)]
    warm_times = pre.index[-min(400, len(pre)) :]
    for ts in warm_times:
        votes = vote_at(wide, ts)
        for h, v in votes.items():
            if v.vote in ("BUY", "SELL") and v.fut_ret is not None:
                # resolve immediately with signed ret as hit proxy
                hit = 1.0 if (v.fut_ret > 0 and v.vote == "BUY") or (v.fut_ret < 0 and v.vote == "SELL") else 0.0
                prev = tracker.hit_ewma.get(h, 0.5)
                tracker.hit_ewma[h] = 0.05 * hit + 0.95 * prev
                tracker.samples[h] = tracker.samples.get(h, 0) + 1

    t0, t1 = 9 * 60 + 20, 15 * 60 + 10
    times = [t for t in day.index if t0 <= t.hour * 60 + t.minute <= t1]

    for ts in times:
        votes = vote_at(wide, ts)
        longer = longer_consensus(votes, ENTRY, tracker)
        sticky = longer_consensus(votes, STICKY, tracker)
        short = votes.get(2).vote if votes.get(2) else "FLAT"
        n_buy = count_direction(votes, ENTRY, "BUY")
        n_sell = count_direction(votes, ENTRY, "SELL")
        spot = float(day.loc[ts, "BANKNIFTY"]) if "BANKNIFTY" in day.columns else float("nan")

        # manage position
        if st.pos is not None:
            px = px_at(opt, st.pos.sym, ts) or st.pos.entry_px
            unreal = (px / st.pos.entry_px) - 1.0
            why = None
            if unreal <= -STOP_LOSS_PCT:
                why = "stop_loss"
                st.cool_until = ts + pd.Timedelta(seconds=COOLDOWN_AFTER_STOP_SEC)
            elif unreal >= TAKE_PROFIT_PCT:
                why = "take_profit"
            else:
                pos_dir = "BUY" if st.pos.side == "CE" else "SELL"
                if short != "FLAT" and short != pos_dir and sticky == pos_dir:
                    why = None  # sticky hold
                elif longer != "FLAT" and longer != pos_dir:
                    why = "longer_flip"
                elif ts.hour * 60 + ts.minute >= t1:
                    why = "eod"
            if why:
                buy_to = st.pos.entry_px * st.pos.qty
                sell_to = px * st.pos.qty
                chg = option_leg_charges(buy_to, "BUY").total + option_leg_charges(sell_to, "SELL").total
                gross = (px - st.pos.entry_px) * st.pos.qty
                net = gross - chg
                st.cash += sell_to - option_leg_charges(sell_to, "SELL").total
                # entry already deducted buy+buy_charges at entry
                st.day_pnl += net
                st.trades.append(
                    dict(
                        entry=str(st.pos.entry_t),
                        exit=str(ts),
                        side=st.pos.side,
                        sym=st.pos.sym,
                        entry_px=st.pos.entry_px,
                        exit_px=px,
                        lots=st.pos.lots,
                        gross=gross,
                        charges=chg,
                        net=net,
                        why=why,
                    )
                )
                st.pos = None
            continue

        # flat: entries
        if st.cool_until is not None and ts < st.cool_until:
            continue
        if st.n_trades >= MAX_TRADES_PER_DAY:
            continue
        if st.day_pnl <= -DAILY_LOSS_BREAKER_PCT * capital:
            continue
        if longer == "BUY" and n_buy >= MIN_ENTRY_CONSENSUS:
            side = "CE"
        elif longer == "SELL" and n_sell >= MIN_ENTRY_CONSENSUS:
            side = "PE"
        else:
            continue
        pick = pick_option(opt, ts, side, st.cash, spot)
        if not pick:
            continue
        turn = pick["px"] * pick["qty"]
        bch = option_leg_charges(turn, "BUY").total
        if turn + bch + 30 > st.cash:
            continue
        st.cash -= turn + bch
        st.pos = Pos(side, pick["sym"], pick["strike"], ts, pick["px"], pick["lots"], pick["qty"])
        st.n_trades += 1

    # force flat EOD
    if st.pos is not None:
        ts = times[-1]
        px = px_at(opt, st.pos.sym, ts) or st.pos.entry_px
        buy_to = st.pos.entry_px * st.pos.qty
        sell_to = px * st.pos.qty
        chg = option_leg_charges(buy_to, "BUY").total + option_leg_charges(sell_to, "SELL").total
        gross = (px - st.pos.entry_px) * st.pos.qty
        net = gross - chg
        st.cash += sell_to - option_leg_charges(sell_to, "SELL").total
        st.day_pnl += net
        st.trades.append(
            dict(
                entry=str(st.pos.entry_t),
                exit=str(ts),
                side=st.pos.side,
                sym=st.pos.sym,
                entry_px=st.pos.entry_px,
                exit_px=px,
                lots=st.pos.lots,
                gross=gross,
                charges=chg,
                net=net,
                why="eod",
            )
        )
        st.pos = None
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exam-day", default="2026-07-10")
    ap.add_argument("--capital", type=float, default=1000.0)
    ap.add_argument("--lookback-days", type=int, default=20)
    args = ap.parse_args()

    print("=" * 72)
    print(f"SEC-POLICY BLIND EXAM  {args.exam_day}  capital=Rs{args.capital:.0f}")
    print("Proxy: 1-min bars for 2/5/10/20/30 horizons (NOT true seconds)")
    print("Train/warm < exam day only")
    print("=" * 72)

    raw = load_fut_banks(args.exam_day, args.lookback_days)
    wide = pivot_closes(raw)
    if "BANKNIFTY" not in wide.columns:
        # try alternate naming
        print("columns:", list(wide.columns)[:20])
        raise SystemExit("BANKNIFTY column missing after pivot")
    pre_max = wide.loc[wide.index < pd.Timestamp(args.exam_day)].index.max()
    print(f"Leak check: max pre-exam ts = {pre_max}  (must be < {args.exam_day})")
    assert pre_max < pd.Timestamp(args.exam_day)

    opt = load_opt(args.exam_day)
    st = simulate(wide, opt, args.exam_day, args.capital)

    wins = sum(1 for t in st.trades if t["net"] > 0)
    gross = sum(t["gross"] for t in st.trades)
    chg = sum(t["charges"] for t in st.trades)
    net = sum(t["net"] for t in st.trades)

    out_dir = ROOT / "output" / "sim" / f"blind_{args.exam_day.replace('-', '')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if st.trades:
        pd.DataFrame(st.trades).to_csv(out_dir / "trades.csv", index=False)

    report = [
        "=" * 64,
        f"SEC-POLICY BLIND  {args.exam_day}  (warm < {args.exam_day})",
        "=" * 64,
        "DATA: 1-min proxy horizons (no second CE/PE history available).",
        f"Leak check        : PASS (max warm ts < exam day)",
        "",
        f"Start -> End      : Rs {args.capital:.0f} -> Rs {st.cash:.2f}",
        f"Net P&L           : Rs {net:+.2f}",
        f"Trades / Wins     : {len(st.trades)} / {wins}",
        f"Gross / Charges   : Rs {gross:+.2f} / Rs {chg:.2f}",
        "",
        "NOTE: Not a true sub-second forward test. Same blind calendar protocol",
        "as prior day/min exams; economics use Jul-10 option 1-min tape.",
        "=" * 64,
    ]
    text = "\n".join(report)
    (out_dir / "report_blind.txt").write_text(text, encoding="utf-8")
    print(text)
    if st.trades:
        print("\nTrades:")
        for t in st.trades:
            print(
                f"  {t['side']} {t['sym']} {t['entry_px']:.1f}->{t['exit_px']:.1f} "
                f"net={t['net']:+.0f} ({t['why']})"
            )
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
