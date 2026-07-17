"""
Improved day sim targeting +Rs200 after charges on Rs1000 capital.

No Jul-10 peek in training/tuning. Train strictly before sim day.
Key upgrades vs v1 (which lost to fees on junk OTM):
- Higher confidence + weighted bank agreement ON ENTRY
- Pick closest-to-ATM affordable OTM (higher delta), not cheapest junk
- Charge filter: skip if RT charges > 15% of premium
- Fewer trades (max 4/day), cooldown after loss
- Hold winners longer (trail), cut losers faster
- Optional: tune params on days BEFORE sim day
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

from config import DATA_DIR, LGBM_PARAMS, PRIMARY_BANK_SYMBOLS, TRADING
from src.bank_weights import normalize_weights
from src.data_loader import build_aligned_panel
from src.features import add_features, col, feature_columns
from src.models import ModelBundle, generate_signals, train_models
from src.regime_filter import apply_regime_filter
from src.zerodha_charges import estimate_round_trip_at_entry, option_leg_charges

LOT = TRADING["lot_size"]


@dataclass
class SimConfig:
    day: str = "2026-07-10"
    start_hm: str = "10:00"
    end_hm: str = "15:00"
    capital: float = 1000.0
    confidence: float = 0.78
    hold_minutes: int = 8
    sl_premium_pct: float = 0.22
    tp_premium_pct: float = 0.35
    trail_start_pct: float = 0.18
    trail_giveback_pct: float = 0.10
    bank_weight_entry: float = 0.70
    bank_weight_exit: float = 0.70
    cash_buffer: float = 40.0
    max_charge_frac: float = 0.15
    min_premium: float = 20.0
    max_premium: float = 58.0  # must fit ~Rs1000
    max_trades: int = 4
    cooldown_minutes: int = 15
    train_days: int = 55
    forward_bars: int = 5  # predict slightly longer move
    min_move_label: float = 0.00035  # ~0.035% BNF for label_up


@dataclass
class Position:
    side: str
    opt_symbol: str
    option_type: str
    strike: float
    entry_time: pd.Timestamp
    entry_prem: float
    qty: int
    exit_deadline: pd.Timestamp
    stop_prem: float
    peak_prem: float


@dataclass
class SimState:
    cash: float
    position: Position | None = None
    trades: list[dict] = field(default_factory=list)
    signals_log: list[dict] = field(default_factory=list)
    skips: list[dict] = field(default_factory=list)
    trades_today: int = 0
    cooldown_until: pd.Timestamp | None = None


def _hm_to_min(hm: str) -> int:
    h, m = map(int, hm.split(":"))
    return h * 60 + m


def load_bnf_banks(day: str) -> pd.DataFrame:
    for name in ("train_1min.csv", "live_1min.csv", "history_3y_1min.csv"):
        path = DATA_DIR / "kite" / name
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["timestamp"])
        part = df.loc[df["timestamp"].dt.strftime("%Y-%m-%d") == day].copy()
        if not part.empty:
            return part
    raise FileNotFoundError(f"No BNF/bank bars for {day}")


def load_options(day: str) -> pd.DataFrame:
    path = DATA_DIR / "kite" / "sim" / f"options_{day.replace('-', '')}_1min.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path} — fetch with fetch_sim_day_options.py")
    return pd.read_csv(path, parse_dates=["timestamp"])


def train_before_day(day: str, cfg: SimConfig) -> ModelBundle:
    """Train on data strictly before sim day — stronger move labels."""
    path = DATA_DIR / "kite" / "train_1min.csv"
    if not path.exists():
        path = DATA_DIR / "kite" / "history_3y_1min.csv"
    raw = pd.read_csv(path, parse_dates=["timestamp"])
    cutoff = pd.Timestamp(day)
    raw = raw.loc[raw["timestamp"] < cutoff].copy()
    start = cutoff - pd.Timedelta(days=cfg.train_days)
    raw = raw.loc[raw["timestamp"] >= start].copy()
    print(f"Training on {raw['timestamp'].min()} -> {raw['timestamp'].max()} ({len(raw):,} rows)")

    panel = build_aligned_panel(raw)
    featured = add_features(panel)

    # Stronger label: meaningful forward move (not tiny noise)
    target = col("BANKNIFTY_FUT", "close")
    fwd = featured[target].shift(-cfg.forward_bars)
    ret = (fwd - featured[target]) / featured[target]
    featured["label_up"] = (ret >= cfg.min_move_label).astype(int)
    # PE-friendly down label for dual model
    featured["label_pe_up"] = (ret <= -cfg.min_move_label).astype(int)
    featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])

    # Extra momentum features for this bundle
    featured["ret_mom_align"] = (
        np.sign(featured["ret_1m"]) == np.sign(featured["ret_5m"])
    ).astype(int)
    featured["ret_accel"] = featured["ret_1m"] - featured["ret_1m"].shift(1)

    feats = feature_columns(featured)
    for extra in ("ret_mom_align", "ret_accel"):
        if extra in featured.columns and extra not in feats:
            feats.append(extra)

    bundle = train_models(featured, feats, label_col="label_up")
    print(f"  features={len(feats)} pe_model={bundle.has_pe_model} forward={cfg.forward_bars}m")
    return bundle


def weighted_bank_with(featured_row: pd.Series, side: str) -> tuple[float, int]:
    weights = normalize_weights(PRIMARY_BANK_SYMBOLS)
    w = 0.0
    n = 0
    for bank in PRIMARY_BANK_SYMBOLS:
        c = f"{bank}_ret_1m"
        if c not in featured_row.index or pd.isna(featured_row[c]):
            continue
        ret = float(featured_row[c])
        ok = (side == "BUY" and ret > 1e-6) or (side == "SELL" and ret < -1e-6)
        if ok:
            w += weights.get(bank, 0)
            n += 1
    return w, n


def weighted_bank_against(featured_row: pd.Series, side: str) -> tuple[float, int]:
    weights = normalize_weights(PRIMARY_BANK_SYMBOLS)
    w = 0.0
    n = 0
    for bank in PRIMARY_BANK_SYMBOLS:
        c = f"{bank}_ret_1m"
        if c not in featured_row.index or pd.isna(featured_row[c]):
            continue
        ret = float(featured_row[c])
        bad = (side == "BUY" and ret < -1e-6) or (side == "SELL" and ret > 1e-6)
        if bad:
            w += weights.get(bank, 0)
            n += 1
    return w, n


def pick_best_affordable_otm(
    opt_df: pd.DataFrame,
    ts: pd.Timestamp,
    pred_up: int,
    cash: float,
    cfg: SimConfig,
    spot: float,
) -> dict | None:
    """
    Among OTM options that fit capital, pick HIGHEST delta proxy =
    closest strike to spot (not cheapest junk).
    """
    opt_type = "CE" if pred_up == 1 else "PE"
    sub = opt_df.loc[(opt_df["timestamp"] <= ts) & (opt_df["option_type"] == opt_type)]
    if sub.empty:
        return None
    last_ts = sub["timestamp"].max()
    slice_ = sub.loc[sub["timestamp"] == last_ts].copy()
    atm = round(spot / 100) * 100

    if opt_type == "CE":
        slice_ = slice_.loc[slice_["strike"] >= atm]
        # closer to ATM first
        slice_ = slice_.sort_values("strike", ascending=True)
    else:
        slice_ = slice_.loc[slice_["strike"] <= atm]
        slice_ = slice_.sort_values("strike", ascending=False)

    best = None
    for _, row in slice_.iterrows():
        prem = float(row["close"])
        if prem < cfg.min_premium or prem > cfg.max_premium:
            continue
        turnover = prem * LOT
        charges_est = estimate_round_trip_at_entry(turnover)
        if charges_est > cfg.max_charge_frac * turnover:
            continue
        if turnover + charges_est + cfg.cash_buffer > cash:
            continue
        oi = float(row["oi"]) if pd.notna(row.get("oi")) else 0
        vol = float(row["volume"]) if pd.notna(row.get("volume")) else 0
        if oi < 500 and vol < 50:
            continue
        # first hit in closest-to-ATM order is best delta among affordable
        best = {
            "symbol": row["symbol"],
            "strike": float(row["strike"]),
            "option_type": opt_type,
            "premium": prem,
            "turnover": turnover,
            "charges_est": charges_est,
            "oi": oi,
            "volume": vol,
        }
        break
    return best


def option_premium_at(opt_df: pd.DataFrame, symbol: str, ts: pd.Timestamp) -> float | None:
    sub = opt_df.loc[(opt_df["symbol"] == symbol) & (opt_df["timestamp"] <= ts)]
    if sub.empty:
        return None
    return float(sub.iloc[-1]["close"])


def run_sim(cfg: SimConfig) -> SimState:
    bnf = load_bnf_banks(cfg.day)
    opt = load_options(cfg.day)
    bundle = train_before_day(cfg.day, cfg)

    panel = build_aligned_panel(bnf)
    featured = add_features(panel)
    featured["ret_mom_align"] = (
        np.sign(featured["ret_1m"]) == np.sign(featured["ret_5m"])
    ).astype(int)
    featured["ret_accel"] = featured["ret_1m"] - featured["ret_1m"].shift(1)

    start_m = _hm_to_min(cfg.start_hm)
    end_m = _hm_to_min(cfg.end_hm)
    state = SimState(cash=cfg.capital)
    times = [
        t
        for t in featured.index
        if start_m <= t.hour * 60 + t.minute <= end_m
    ]

    print(f"\nSim {cfg.day} {cfg.start_hm}-{cfg.end_hm} | Rs {cfg.capital} | conf>={cfg.confidence:.0%}")
    print(f"Bars={len(times)} option_syms={opt['symbol'].nunique()} max_trades={cfg.max_trades}\n")

    for ts in times:
        # --- exits ---
        if state.position is not None:
            prem = option_premium_at(opt, state.position.opt_symbol, ts)
            if prem is None:
                prem = state.position.entry_prem
            state.position.peak_prem = max(state.position.peak_prem, prem)
            reason = None

            if prem <= state.position.stop_prem:
                reason = "stop_loss"
            elif prem >= state.position.entry_prem * (1 + cfg.tp_premium_pct):
                reason = "take_profit"
            elif (
                state.position.peak_prem
                >= state.position.entry_prem * (1 + cfg.trail_start_pct)
                and prem
                <= state.position.peak_prem * (1 - cfg.trail_giveback_pct)
            ):
                reason = "trail_exit"
            elif ts >= state.position.exit_deadline:
                reason = "time_exit"
            else:
                w_against, n_against = weighted_bank_against(
                    featured.loc[ts], state.position.side
                )
                if n_against >= 5 and w_against >= cfg.bank_weight_exit:
                    reason = f"bank_flip_w{w_against:.0%}"
            if ts.hour * 60 + ts.minute >= end_m:
                reason = reason or "session_end"

            if reason:
                pos = state.position
                buy_to = pos.entry_prem * pos.qty
                sell_to = prem * pos.qty
                buy_ch = option_leg_charges(buy_to, "BUY").total
                sell_ch = option_leg_charges(sell_to, "SELL").total
                gross = (prem - pos.entry_prem) * pos.qty
                net = gross - buy_ch - sell_ch
                state.cash += sell_to - sell_ch
                state.trades.append(
                    {
                        "entry_time": str(pos.entry_time),
                        "exit_time": str(ts),
                        "side": pos.side,
                        "symbol": pos.opt_symbol,
                        "strike": pos.strike,
                        "entry_prem": pos.entry_prem,
                        "exit_prem": prem,
                        "gross_pnl": round(gross, 2),
                        "charges": round(buy_ch + sell_ch, 2),
                        "net_pnl": round(net, 2),
                        "exit_reason": reason,
                        "cash_after": round(state.cash, 2),
                    }
                )
                print(
                    f"  CLOSE {ts.strftime('%H:%M')} {pos.opt_symbol} @ {prem:.2f} "
                    f"({reason}) net {net:+.0f} cash={state.cash:.0f}"
                )
                if net < 0:
                    state.cooldown_until = ts + timedelta(minutes=cfg.cooldown_minutes)
                state.position = None

        if state.position is not None:
            continue
        if state.trades_today >= cfg.max_trades:
            continue
        if state.cooldown_until is not None and ts < state.cooldown_until:
            continue
        if ts.hour * 60 + ts.minute > end_m - 3:
            continue

        row = featured.loc[[ts]]
        # ensure feature cols exist
        missing = [c for c in bundle.feature_cols if c not in row.columns]
        for c in missing:
            row[c] = 0.0
        try:
            probs = bundle.predict_proba(row[bundle.feature_cols])
        except Exception:
            continue
        regime = apply_regime_filter(row)
        # soften regime for momentum days: still require bank agreement via our weight gate
        sigs = generate_signals(probs, regime, confidence=cfg.confidence)
        sig = sigs.iloc[0]
        conf = float(sig["confidence"])
        pred_up = int(sig["pred_up"])
        take = bool(sig["take_trade"])
        # Also allow high-conf even if regime slightly fails IF banks heavily agree
        side = "BUY" if pred_up == 1 else "SELL"
        w_with, n_with = weighted_bank_with(featured.loc[ts], side)
        mom_ok = bool(featured.loc[ts].get("ret_mom_align", 0) == 1)
        bnf_ret = float(featured.loc[ts]["ret_1m"]) if pd.notna(featured.loc[ts]["ret_1m"]) else 0.0
        dir_ok = (side == "BUY" and bnf_ret > 0) or (side == "SELL" and bnf_ret < 0)

        strong = (
            conf >= cfg.confidence
            and bool(sig["models_agree"])
            and w_with >= cfg.bank_weight_entry
            and n_with >= 5
            and mom_ok
            and dir_ok
        )
        # prefer model take_trade but allow our stronger gate
        if not (take or strong):
            state.signals_log.append(
                {"time": str(ts), "conf": conf, "take": False, "strong": False}
            )
            continue
        if not strong:
            state.skips.append({"time": str(ts), "reason": "banks_or_mom_weak", "conf": conf})
            continue

        state.signals_log.append(
            {"time": str(ts), "conf": conf, "take": True, "strong": True, "w_with": w_with}
        )

        spot = float(featured.loc[ts, "BANKNIFTY_FUT__close"])
        pick = pick_best_affordable_otm(opt, ts, pred_up, state.cash, cfg, spot)
        if pick is None:
            state.skips.append({"time": str(ts), "reason": "no_fit_option", "cash": state.cash})
            continue

        buy_to = pick["turnover"]
        buy_ch = option_leg_charges(buy_to, "BUY").total
        if buy_to + buy_ch + cfg.cash_buffer > state.cash:
            continue

        state.cash -= buy_to + buy_ch
        state.position = Position(
            side=side,
            opt_symbol=pick["symbol"],
            option_type=pick["option_type"],
            strike=pick["strike"],
            entry_time=ts,
            entry_prem=pick["premium"],
            qty=LOT,
            exit_deadline=ts + timedelta(minutes=cfg.hold_minutes),
            stop_prem=pick["premium"] * (1.0 - cfg.sl_premium_pct),
            peak_prem=pick["premium"],
        )
        state.trades_today += 1
        print(
            f"  OPEN  {ts.strftime('%H:%M')} {side} {pick['symbol']} @ {pick['premium']:.2f} "
            f"strike={pick['strike']:.0f} conf={conf:.0%} banks={w_with:.0%} cash={state.cash:.0f}"
        )

    # force flat
    if state.position is not None:
        ts = times[-1]
        prem = option_premium_at(opt, state.position.opt_symbol, ts) or state.position.entry_prem
        pos = state.position
        buy_to = pos.entry_prem * pos.qty
        sell_to = prem * pos.qty
        buy_ch = option_leg_charges(buy_to, "BUY").total
        sell_ch = option_leg_charges(sell_to, "SELL").total
        gross = (prem - pos.entry_prem) * pos.qty
        net = gross - buy_ch - sell_ch
        state.cash += sell_to - sell_ch
        state.trades.append(
            {
                "entry_time": str(pos.entry_time),
                "exit_time": str(ts),
                "side": pos.side,
                "symbol": pos.opt_symbol,
                "strike": pos.strike,
                "entry_prem": pos.entry_prem,
                "exit_prem": prem,
                "gross_pnl": round(gross, 2),
                "charges": round(buy_ch + sell_ch, 2),
                "net_pnl": round(net, 2),
                "exit_reason": "force_flat",
                "cash_after": round(state.cash, 2),
            }
        )
        state.position = None

    return state


def write_report(state: SimState, cfg: SimConfig) -> Path:
    out = Path("output") / "sim" / f"day_{cfg.day.replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    trades = pd.DataFrame(state.trades)
    if not trades.empty:
        trades.to_csv(out / "trades_v2.csv", index=False)
    net = float(trades["net_pnl"].sum()) if len(trades) else 0.0
    charges = float(trades["charges"].sum()) if len(trades) else 0.0
    gross = float(trades["gross_pnl"].sum()) if len(trades) else 0.0
    wins = int((trades["net_pnl"] > 0).sum()) if len(trades) else 0
    n = len(trades)
    lines = [
        "=" * 60,
        "DAY SIM v2 REPORT",
        "=" * 60,
        f"Day              : {cfg.day} {cfg.start_hm}-{cfg.end_hm}",
        f"Start capital    : Rs {cfg.capital:,.2f}",
        f"End cash         : Rs {state.cash:,.2f}",
        f"Net P&L          : Rs {state.cash - cfg.capital:+,.2f}",
        f"Trades           : {n} (max {cfg.max_trades})",
        f"Wins / losses    : {wins} / {n - wins}" if n else "Wins / losses    : n/a",
        f"Gross premium    : Rs {gross:+,.2f}",
        f"Charges          : Rs {charges:,.2f}",
        f"Net after charges: Rs {net:+,.2f}",
        f"Conf threshold   : {cfg.confidence:.0%}",
        f"Train days       : {cfg.train_days} before {cfg.day}",
        "=" * 60,
    ]
    text = "\n".join(lines)
    (out / "report_v2.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    return out / "report_v2.txt"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--day", default="2026-07-10")
    p.add_argument("--capital", type=float, default=1000.0)
    p.add_argument("--confidence", type=float, default=0.78)
    p.add_argument("--max-trades", type=int, default=4)
    args = p.parse_args()
    cfg = SimConfig(
        day=args.day,
        capital=args.capital,
        confidence=args.confidence,
        max_trades=args.max_trades,
    )
    state = run_sim(cfg)
    write_report(state, cfg)
    pnl = state.cash - cfg.capital
    if pnl >= 200:
        print(f"\nTARGET MET: +{pnl:.0f} >= +200")
        sys.exit(0)
    print(f"\nTARGET NOT MET: {pnl:+.0f} (need +200)")
    sys.exit(2)


if __name__ == "__main__":
    main()
