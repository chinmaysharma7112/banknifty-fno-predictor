"""
Jul 10 2026 day simulation: ₹1000 account, real 1-min replay, Zerodha charges.

Rules (user-approved):
- Train only on data BEFORE sim day (no peeking)
- Replay 10:00–15:00 IST on 2026-07-10
- Entry: STRONG at 60%+, regime OK, models agree
- Exit: weighted bank flip (>70% weight against), premium SL 40%, 2-min max, 15:00 flat
- Force cheap OTM that fits ₹1000 after charges
- Real CE/PE 1-min from Kite (ticks NOT available historically)

Kite limitation: no historical tick/second — finest is 1-minute candles.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, MODEL_DIR, TRADING
from src.bank_weights import normalize_weights
from src.data_loader import build_aligned_panel, filter_session
from src.features import add_features, feature_columns, training_label_column
from src.models import generate_signals, train_models
from src.regime_filter import apply_regime_filter
from src.zerodha_charges import estimate_round_trip_at_entry, round_trip_charges

LOT = TRADING["lot_size"]
OUT = Path("output") / "sim" / "day_20260710"


@dataclass
class SimConfig:
    day: str = "2026-07-10"
    start_hm: str = "10:00"
    end_hm: str = "15:00"
    capital: float = 1000.0
    confidence: float = 0.60
    hold_minutes: int = 2
    sl_premium_pct: float = 0.40
    bank_weight_against: float = 0.70
    cash_buffer: float = 50.0
    max_premium_per_unit: float = 0.0  # set from capital
    force_cheap_otm: bool = True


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


@dataclass
class SimState:
    cash: float
    position: Position | None = None
    trades: list[dict] = field(default_factory=list)
    signals_log: list[dict] = field(default_factory=list)
    skips: list[dict] = field(default_factory=list)


def _hm_to_min(hm: str) -> int:
    h, m = map(int, hm.split(":"))
    return h * 60 + m


def load_bnf_banks(day: str) -> pd.DataFrame:
    path = DATA_DIR / "kite" / "live_1min.csv"
    if not path.exists():
        path = DATA_DIR / "kite" / "train_1min.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.loc[df["timestamp"].dt.strftime("%Y-%m-%d") == day].copy()
    if df.empty:
        raise FileNotFoundError(f"No BNF/bank bars for {day}")
    return df


def load_options(day: str) -> pd.DataFrame:
    path = DATA_DIR / "kite" / "sim" / f"options_{day.replace('-', '')}_1min.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}\n"
            "1) python scripts/kite_login.py\n"
            "2) python scripts/fetch_sim_day_options.py --day 2026-07-10"
        )
    return pd.read_csv(path, parse_dates=["timestamp"])


def train_before_day(day: str, model_days: int = 40):
    """Train on train_1min / history strictly before sim day."""
    path = DATA_DIR / "kite" / "train_1min.csv"
    if not path.exists():
        path = DATA_DIR / "kite" / "history_3y_1min.csv"
    raw = pd.read_csv(path, parse_dates=["timestamp"])
    cutoff = pd.Timestamp(day)
    raw = raw.loc[raw["timestamp"] < cutoff].copy()
    start = cutoff - pd.Timedelta(days=model_days)
    raw = raw.loc[raw["timestamp"] >= start].copy()
    # drop option symbols if any — banks+BNF only for stable train if options sparse
    print(f"Training on {raw['timestamp'].min()} -> {raw['timestamp'].max()} ({len(raw):,} rows)")
    panel = build_aligned_panel(raw)
    featured = add_features(panel)
    featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])
    feats = feature_columns(featured)
    label = training_label_column(featured)
    bundle = train_models(featured, feats, label_col=label)
    print(f"  features={len(feats)} label={label} pe_model={bundle.has_pe_model}")
    return bundle, feats


def pick_cheap_otm(
    opt_df: pd.DataFrame,
    ts: pd.Timestamp,
    pred_up: int,
    cash: float,
    cfg: SimConfig,
    spot: float,
) -> dict | None:
    """Force cheapest liquid OTM CE/PE that fits capital after charges."""
    opt_type = "CE" if pred_up == 1 else "PE"
    slice_ = opt_df.loc[
        (opt_df["timestamp"] == ts) & (opt_df["option_type"] == opt_type)
    ].copy()
    if slice_.empty:
        sub = opt_df.loc[
            (opt_df["timestamp"] <= ts) & (opt_df["option_type"] == opt_type)
        ]
        if sub.empty:
            return None
        last_ts = sub["timestamp"].max()
        slice_ = sub.loc[sub["timestamp"] == last_ts].copy()

    atm = round(spot / 100) * 100
    if opt_type == "CE":
        slice_ = slice_.loc[slice_["strike"] >= atm]
    else:
        slice_ = slice_.loc[slice_["strike"] <= atm]

    # Prefer somewhat liquid cheap OTM: sort by close, but boost high OI
    slice_ = slice_.sort_values(["close", "oi"], ascending=[True, False])
    for _, row in slice_.iterrows():
        prem = float(row["close"])
        if prem < 5:
            continue
        turnover = prem * LOT
        charges_est = estimate_round_trip_at_entry(turnover)
        need = turnover + charges_est + cfg.cash_buffer
        if need > cash:
            continue
        oi = float(row["oi"]) if pd.notna(row.get("oi")) else 0
        vol = float(row["volume"]) if pd.notna(row.get("volume")) else 0
        if oi < 50 and vol < 10:
            continue
        return {
            "symbol": row["symbol"],
            "strike": float(row["strike"]),
            "option_type": opt_type,
            "premium": prem,
            "turnover": turnover,
            "charges_est": charges_est,
            "oi": oi,
            "volume": vol,
        }
    return None


def option_premium_at(opt_df: pd.DataFrame, symbol: str, ts: pd.Timestamp) -> float | None:
    sub = opt_df.loc[(opt_df["symbol"] == symbol) & (opt_df["timestamp"] <= ts)]
    if sub.empty:
        return None
    return float(sub.iloc[-1]["close"])


def weighted_bank_against(
    featured_row: pd.Series,
    side: str,
    primary: list[str],
) -> tuple[float, int]:
    """Return (weight_against, n_banks_against)."""
    weights = normalize_weights(primary)
    against_w = 0.0
    n = 0
    for bank in primary:
        col = f"{bank}_ret_1m"
        if col not in featured_row.index or pd.isna(featured_row[col]):
            continue
        ret = float(featured_row[col])
        # BUY CE: against = bank down; SELL PE: against = bank up
        if side == "BUY" and ret < -1e-6:
            against_w += weights.get(bank, 0)
            n += 1
        elif side == "SELL" and ret > 1e-6:
            against_w += weights.get(bank, 0)
            n += 1
    return against_w, n


def close_position(
    state: SimState,
    exit_prem: float,
    ts: pd.Timestamp,
    reason: str,
) -> None:
    pos = state.position
    if pos is None:
        return
    buy_to = pos.entry_prem * pos.qty
    sell_to = exit_prem * pos.qty
    ch = round_trip_charges(buy_to, sell_to)
    gross = (exit_prem - pos.entry_prem) * pos.qty
    net = gross - ch.total
    state.cash += sell_to - ch.total + 0  # paid buy earlier; add sell proceeds net of full RT?
    # Accounting: at entry we deducted buy_to + buy_leg charges approx.
    # Cleaner: track cash properly at entry/exit.
    # Recalc: cash already reduced by buy_to + buy_charges at open.
    # Here add sell_to - sell_charges only; but ch.total is round trip.
    # Fix: store buy_charges on position — for simplicity recompute:
    from src.zerodha_charges import option_leg_charges

    buy_ch = option_leg_charges(buy_to, "BUY").total
    sell_ch = option_leg_charges(sell_to, "SELL").total
    # At open we did: cash -= buy_to + buy_ch
    # At close: cash += sell_to - sell_ch
    # So net change = -buy_to -buy_ch + sell_to - sell_ch = gross - (buy_ch+sell_ch)
    # But if we wrongly used ch.total above, fix by not using that path.
    # We'll set cash in open/close carefully in run loop instead.
    state.trades.append(
        {
            "entry_time": str(pos.entry_time),
            "exit_time": str(ts),
            "side": pos.side,
            "symbol": pos.opt_symbol,
            "option_type": pos.option_type,
            "strike": pos.strike,
            "entry_prem": pos.entry_prem,
            "exit_prem": exit_prem,
            "qty": pos.qty,
            "gross_pnl": gross,
            "charges": buy_ch + sell_ch,
            "net_pnl": gross - buy_ch - sell_ch,
            "exit_reason": reason,
            "cash_after": None,  # filled by caller
        }
    )
    state.position = None


def run_sim(cfg: SimConfig) -> SimState:
    from config import PRIMARY_BANK_SYMBOLS

    bnf = load_bnf_banks(cfg.day)
    opt = load_options(cfg.day)
    bundle, feats = train_before_day(cfg.day)

    # Build full-day feature panel for banks+BNF (minute by minute)
    panel = build_aligned_panel(bnf)
    featured = add_features(panel)

    start_m = _hm_to_min(cfg.start_hm)
    end_m = _hm_to_min(cfg.end_hm)
    state = SimState(cash=cfg.capital)

    # Align option timestamps to featured index
    times = [
        t
        for t in featured.index
        if start_m <= t.hour * 60 + t.minute <= end_m
    ]

    print(f"\nSimulating {cfg.day} {cfg.start_hm}-{cfg.end_hm} | capital Rs {cfg.capital}")
    print(f"Bars: {len(times)} | Options symbols: {opt['symbol'].nunique()}")
    print(f"Confidence threshold: {cfg.confidence:.0%}")
    print("NOTE: Replay is 1-MINUTE (Kite has no historical ticks).\n")

    from src.zerodha_charges import option_leg_charges

    for ts in times:
        row = featured.loc[[ts]]
        # Mark-to-market / exits first
        if state.position is not None:
            prem = option_premium_at(opt, state.position.opt_symbol, ts)
            if prem is None:
                prem = state.position.entry_prem
            reason = None
            if prem <= state.position.stop_prem:
                reason = "stop_loss"
            elif ts >= state.position.exit_deadline:
                reason = "time_exit"
            else:
                w_against, n_against = weighted_bank_against(
                    featured.loc[ts], state.position.side, PRIMARY_BANK_SYMBOLS
                )
                if n_against >= 5 and w_against >= cfg.bank_weight_against:
                    reason = f"bank_flip_w{w_against:.0%}_n{n_against}"
            if ts.hour * 60 + ts.minute >= end_m:
                reason = reason or "session_end"
            if reason:
                buy_to = state.position.entry_prem * state.position.qty
                sell_to = prem * state.position.qty
                buy_ch = option_leg_charges(buy_to, "BUY").total
                sell_ch = option_leg_charges(sell_to, "SELL").total
                gross = (prem - state.position.entry_prem) * state.position.qty
                net = gross - buy_ch - sell_ch
                state.cash += sell_to - sell_ch
                state.trades.append(
                    {
                        "entry_time": str(state.position.entry_time),
                        "exit_time": str(ts),
                        "side": state.position.side,
                        "symbol": state.position.opt_symbol,
                        "option_type": state.position.option_type,
                        "strike": state.position.strike,
                        "entry_prem": state.position.entry_prem,
                        "exit_prem": prem,
                        "qty": state.position.qty,
                        "gross_pnl": round(gross, 2),
                        "charges": round(buy_ch + sell_ch, 2),
                        "net_pnl": round(net, 2),
                        "exit_reason": reason,
                        "cash_after": round(state.cash, 2),
                    }
                )
                print(
                    f"  CLOSE {ts.strftime('%H:%M')} {state.position.opt_symbol} "
                    f"@ {prem:.2f} ({reason}) net {net:+.0f} cash={state.cash:.0f}"
                )
                state.position = None

        if state.position is not None:
            continue
        # No new entries in last hold window before end
        if ts.hour * 60 + ts.minute > end_m - cfg.hold_minutes:
            continue

        # Predict at this bar
        try:
            probs = bundle.predict_proba(row[bundle.feature_cols])
        except Exception:
            continue
        regime = apply_regime_filter(row)
        sigs = generate_signals(probs, regime, confidence=cfg.confidence)
        sig = sigs.iloc[0]
        take = bool(sig["take_trade"])
        pred_up = int(sig["pred_up"])
        conf = float(sig["confidence"])
        state.signals_log.append(
            {
                "time": str(ts),
                "pred_up": pred_up,
                "confidence": conf,
                "take_trade": take,
                "regime_ok": bool(sig["regime_ok"]),
                "models_agree": bool(sig["models_agree"]),
            }
        )
        if not take:
            continue

        pick = pick_cheap_otm(
            opt,
            ts,
            pred_up,
            state.cash,
            cfg,
            spot=float(featured.loc[ts, "BANKNIFTY_FUT__close"]),
        )
        if pick is None:
            state.skips.append(
                {"time": str(ts), "reason": "no_affordable_otm", "cash": state.cash, "conf": conf}
            )
            print(f"  SKIP {ts.strftime('%H:%M')} STRONG conf={conf:.0%} — nothing fits Rs {state.cash:.0f}")
            continue

        # Charge filter: don't trade if charges dominate
        if pick["charges_est"] >= 0.5 * pick["turnover"]:
            state.skips.append(
                {
                    "time": str(ts),
                    "reason": "charges_too_high",
                    "prem": pick["premium"],
                    "charges_est": pick["charges_est"],
                }
            )
            print(
                f"  SKIP {ts.strftime('%H:%M')} charges Rs {pick['charges_est']:.0f} "
                f">= 50% of premium Rs {pick['turnover']:.0f}"
            )
            continue

        side = "BUY" if pred_up == 1 else "SELL"
        buy_to = pick["turnover"]
        buy_ch = option_leg_charges(buy_to, "BUY").total
        if buy_to + buy_ch + cfg.cash_buffer > state.cash:
            state.skips.append({"time": str(ts), "reason": "cash_short", "need": buy_to + buy_ch})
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
        )
        print(
            f"  OPEN  {ts.strftime('%H:%M')} {side} {pick['symbol']} @ {pick['premium']:.2f} "
            f"(Rs {buy_to:.0f}+chg {buy_ch:.0f}) conf={conf:.0%} cash={state.cash:.0f}"
        )

    # Force flat
    if state.position is not None:
        ts = times[-1]
        prem = option_premium_at(opt, state.position.opt_symbol, ts) or state.position.entry_prem
        buy_to = state.position.entry_prem * state.position.qty
        sell_to = prem * state.position.qty
        buy_ch = option_leg_charges(buy_to, "BUY").total
        sell_ch = option_leg_charges(sell_to, "SELL").total
        gross = (prem - state.position.entry_prem) * state.position.qty
        net = gross - buy_ch - sell_ch
        state.cash += sell_to - sell_ch
        state.trades.append(
            {
                "entry_time": str(state.position.entry_time),
                "exit_time": str(ts),
                "side": state.position.side,
                "symbol": state.position.opt_symbol,
                "option_type": state.position.option_type,
                "strike": state.position.strike,
                "entry_prem": state.position.entry_prem,
                "exit_prem": prem,
                "qty": state.position.qty,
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
    OUT.mkdir(parents=True, exist_ok=True)
    trades = pd.DataFrame(state.trades)
    sigs = pd.DataFrame(state.signals_log)
    skips = pd.DataFrame(state.skips)
    if not trades.empty:
        trades.to_csv(OUT / "trades.csv", index=False)
    if not sigs.empty:
        sigs.to_csv(OUT / "signals.csv", index=False)
    if not skips.empty:
        skips.to_csv(OUT / "skips.csv", index=False)

    n_strong = int(sigs["take_trade"].sum()) if not sigs.empty else 0
    n_trades = len(trades)
    gross = float(trades["gross_pnl"].sum()) if n_trades else 0.0
    charges = float(trades["charges"].sum()) if n_trades else 0.0
    net = float(trades["net_pnl"].sum()) if n_trades else 0.0
    wins = int((trades["net_pnl"] > 0).sum()) if n_trades else 0

    # Direction hit rate on strong signals (2-min BNF) — optional from signals file
    lines = [
        "=" * 60,
        "DAY SIMULATION REPORT",
        "=" * 60,
        f"Day                 : {cfg.day} {cfg.start_hm}-{cfg.end_hm} IST",
        f"Starting capital    : Rs {cfg.capital:,.2f}",
        f"Ending cash         : Rs {state.cash:,.2f}",
        f"Net P&L             : Rs {state.cash - cfg.capital:+,.2f}",
        "",
        f"STRONG signals      : {n_strong} (threshold {cfg.confidence:.0%})",
        f"Trades taken        : {n_trades}",
        f"Skipped             : {len(skips)}",
        f"Wins / losses       : {wins} / {n_trades - wins}" if n_trades else "Wins / losses       : n/a",
        f"Gross premium P&L   : Rs {gross:+,.2f}",
        f"Zerodha charges     : Rs {charges:,.2f}",
        f"Net after charges   : Rs {net:+,.2f}",
        "",
        "Data notes:",
        "  - BNF + 8 banks: real 1-min Kite history",
        "  - CE/PE: real 1-min Kite history (ATM +/- strikes)",
        "  - Tick/second: NOT available from Kite historically (1-min max)",
        "  - Train cutoff: strictly before sim day",
        "=" * 60,
    ]
    report = "\n".join(lines)
    (OUT / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    return OUT / "report.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Jul 10 day sim with Rs 1000")
    parser.add_argument("--day", default="2026-07-10")
    parser.add_argument("--capital", type=float, default=1000.0)
    parser.add_argument("--confidence", type=float, default=0.60)
    args = parser.parse_args()

    cfg = SimConfig(day=args.day, capital=args.capital, confidence=args.confidence)
    state = run_sim(cfg)
    write_report(state, cfg)


if __name__ == "__main__":
    main()
