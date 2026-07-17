"""Paper CE/PE engine — gross P&L first; charges applied at exit into transaction log."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from config import COOLDOWN_AFTER_EXIT_SEC, COOLDOWN_AFTER_LOSS_SEC, OUTPUT_DIR, TRADE_STRIKE_OFFSETS
from src.charges import ChargeBreakdown, estimate_round_trip_at_entry, round_trip_charges
from src.policy import Position, RiskState, PolicyDecision, size_lots

IST = ZoneInfo("Asia/Kolkata")


def _ist_clock(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts or time.time(), IST)
    return dt.strftime("%H:%M:%S")


def _append_event(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")
        f.flush()


@dataclass
class TradeRecord:
    side: str
    option_key: str
    tradingsymbol: str
    strike: float | None
    entry_premium: float
    exit_premium: float
    qty: int
    lots: int
    pnl_gross: float
    charges_total: float
    brokerage: float
    stt: float
    exchange: float
    sebi: float
    stamp: float
    gst: float
    pnl_net: float
    reason: str
    entry_ts: float
    exit_ts: float
    buy_turnover: float
    sell_turnover: float


def _candidate_keys(
    side: str,
    quotes: dict[str, dict],
    capital: float | None = None,
    option_meta: dict[str, dict] | None = None,
) -> list[str]:
    """Small accounts: scan ALL strikes cheapest-first (cheap OTM like a retail trader)."""
    prefix = "CE_" if side == "CE" else "PE_"
    meta = option_meta or {}
    if capital is not None and capital < 25_000:
        keys = sorted(
            {k for k in quotes if k.startswith(prefix)}
            | {k for k in meta if k.startswith(prefix)},
        )
    else:
        allowed = {f"{prefix}{off}" for off in TRADE_STRIKE_OFFSETS}
        keys = [k for k in quotes if k in allowed]
    if not keys:
        keys = [f"{prefix}{off}" for off in TRADE_STRIKE_OFFSETS]

    def sort_key(k: str) -> tuple:
        q = quotes.get(k) or {}
        px = float(q.get("ask") or q.get("ltp") or 0)
        if px <= 0:
            px = 1e9
        try:
            off = int(k.split("_", 1)[1])
        except Exception:
            off = 99
        if capital is not None and capital < 25_000:
            return (px, abs(off))
        return (abs(off), px)

    return sorted(keys, key=sort_key)


def _max_deploy(capital: float) -> float:
    from config import PAPER_CASH_DEPLOY_FRAC, PAPER_MAX_DEPLOY_PER_TRADE

    return min(PAPER_MAX_DEPLOY_PER_TRADE, capital * PAPER_CASH_DEPLOY_FRAC)


@dataclass
class PaperEngine:
    risk: RiskState = field(default_factory=RiskState)
    position: Position | None = None
    trades: list[TradeRecord] = field(default_factory=list)
    lot_size: int = 15
    day_gross: float = 0.0
    day_charges: float = 0.0
    journal_dir: Path = field(default_factory=lambda: OUTPUT_DIR / "paper")
    option_meta: dict[str, dict] = field(default_factory=dict)
    events_path: Path = field(default_factory=lambda: OUTPUT_DIR / "paper" / "live_events.txt")

    def apply(
        self,
        decision: PolicyDecision,
        option_quotes: dict[str, dict],
        now_ts: float | None = None,
        predict_note: str | None = None,
    ) -> str:
        now_ts = now_ts or time.time()
        if decision.action == "ENTER_CE":
            return self._enter("CE", option_quotes, now_ts, predict_note)
        if decision.action == "ENTER_PE":
            return self._enter("PE", option_quotes, now_ts, predict_note)
        if decision.action == "EXIT" and self.position is not None:
            return self._exit(option_quotes, now_ts, decision.reason)
        return decision.action

    def _pick_affordable(self, side: str, quotes: dict[str, dict]) -> tuple[str, float, int] | None:
        cap = self.risk.capital
        deploy_cap = _max_deploy(cap)
        min_prem = 8.0  # skip illiquid pennies
        for key in _candidate_keys(side, quotes, cap, self.option_meta):
            q = quotes.get(key) or {}
            px = float(q.get("ask") or q.get("ltp") or 0)
            if px < min_prem:
                continue
            oi = float(q.get("oi") or 0)
            if oi and oi < 50:
                continue
            # Small account: 1 lot if debit fits deploy cap (target ~Rs 5k, not full ATM cost)
            turn = px * self.lot_size
            chg = estimate_round_trip_at_entry(turn)
            if turn + chg + 50 > deploy_cap or turn + chg + 50 > cap:
                continue
            return key, px, 1
        return None

    def _enter(
        self,
        side: str,
        quotes: dict[str, dict],
        now_ts: float,
        predict_note: str | None = None,
    ) -> str:
        if self.position is not None:
            return "SKIP_ALREADY_IN"
        picked = self._pick_affordable(side, quotes)
        if not picked:
            sample = []
            deploy_cap = _max_deploy(self.risk.capital)
            for key in _candidate_keys(side, quotes, self.risk.capital, self.option_meta)[:12]:
                q = quotes.get(key) or {}
                px = float(q.get("ask") or q.get("ltp") or 0)
                cost = px * self.lot_size if px > 0 else 0
                sample.append(f"{key}={px:.1f}(~Rs{cost:.0f})")
            return (
                f"SKIP_SIZE({' '.join(sample)} lot={self.lot_size} "
                f"deploy_cap=Rs{deploy_cap:.0f})"
            )
        key, px, lots = picked
        qty = lots * self.lot_size
        meta = self.option_meta.get(key) or {}
        sym = str(meta.get("tradingsymbol") or key)
        self.position = Position(
            side=side,
            option_key=key,
            entry_premium=px,
            entry_ts=now_ts,
            qty=qty,
            lots=lots,
        )
        self.risk.trades_today += 1
        pred = predict_note or f"Prediction — buy {side}"
        cost = px * qty
        _append_event(
            self.events_path,
            f"[{_ist_clock(now_ts)}] BUY  {side}  {sym}  @ Rs{px:.1f} x {qty}  "
            f"(cost ~ Rs{cost:,.0f})  |  {pred}  |  balance Rs{self.risk.capital:,.0f}",
        )
        return f"ENTERED_{side}_{key}_x{lots}@{px:.1f}"

    def _exit(self, quotes: dict[str, dict], now_ts: float, reason: str) -> str:
        pos = self.position
        if pos is None:
            return "NO_POS"
        q = quotes.get(pos.option_key) or {}
        px = float(q.get("bid") or q.get("ltp") or pos.entry_premium)
        buy_to = pos.entry_premium * pos.qty
        sell_to = px * pos.qty
        pnl_gross = (px - pos.entry_premium) * pos.qty
        ch = round_trip_charges(buy_to, sell_to)
        pnl_net = pnl_gross - ch.total

        meta = self.option_meta.get(pos.option_key) or {}
        sym = str(meta.get("tradingsymbol") or pos.option_key)
        rec = TradeRecord(
            side=pos.side,
            option_key=pos.option_key,
            tradingsymbol=sym,
            strike=meta.get("strike"),
            entry_premium=pos.entry_premium,
            exit_premium=px,
            qty=pos.qty,
            lots=pos.lots,
            pnl_gross=pnl_gross,
            charges_total=ch.total,
            brokerage=ch.brokerage,
            stt=ch.stt,
            exchange=ch.exchange,
            sebi=ch.sebi,
            stamp=ch.stamp,
            gst=ch.gst,
            pnl_net=pnl_net,
            reason=reason,
            entry_ts=pos.entry_ts,
            exit_ts=now_ts,
            buy_turnover=buy_to,
            sell_turnover=sell_to,
        )
        self.trades.append(rec)
        self._append_journal(rec)

        self.day_gross += pnl_gross
        self.day_charges += ch.total
        self.risk.day_pnl += pnl_net
        self.risk.capital += pnl_net
        if pnl_net < 0:
            self.risk.consecutive_losses += 1
            self.risk.cooldown_until = max(
                self.risk.cooldown_until, now_ts + COOLDOWN_AFTER_LOSS_SEC
            )
        else:
            self.risk.consecutive_losses = 0
        self.position = None
        # (5) cooldown after every exit
        self.risk.cooldown_until = max(self.risk.cooldown_until, now_ts + COOLDOWN_AFTER_EXIT_SEC)
        held = max(0, int(now_ts - pos.entry_ts))
        _append_event(
            self.events_path,
            f"[{_ist_clock(now_ts)}] SELL {pos.side}  {sym}  @ Rs{px:.1f}  "
            f"(held {held}s, {reason})  |  gross {pnl_gross:+.0f}  charges Rs{ch.total:.0f}  "
            f"net {pnl_net:+.0f}  |  balance Rs{self.risk.capital:,.0f}",
        )
        return f"EXITED_{reason}_gross={pnl_gross:+.0f}_chg={ch.total:.0f}_net={pnl_net:+.0f}"

    def _append_journal(self, rec: TradeRecord) -> None:
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        day = datetime.now(IST).strftime("%Y-%m-%d")
        path = self.journal_dir / f"transactions_{day}.csv"
        row = asdict(rec)
        row["entry_ist"] = datetime.fromtimestamp(rec.entry_ts, IST).isoformat(timespec="seconds")
        row["exit_ist"] = datetime.fromtimestamp(rec.exit_ts, IST).isoformat(timespec="seconds")
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)

    def unrealized_gross(self, quotes: dict[str, dict]) -> float | None:
        if self.position is None:
            return None
        q = quotes.get(self.position.option_key) or {}
        px = float(q.get("ltp") or self.position.entry_premium)
        return (px - self.position.entry_premium) * self.position.qty

    def unrealized_pct(self, quotes: dict[str, dict]) -> float | None:
        if self.position is None:
            return None
        q = quotes.get(self.position.option_key) or {}
        px = float(q.get("ltp") or self.position.entry_premium)
        if self.position.entry_premium <= 0:
            return None
        return (px / self.position.entry_premium) - 1.0

    def estimated_open_charges(self) -> ChargeBreakdown | None:
        if self.position is None:
            return None
        t = self.position.entry_premium * self.position.qty
        return round_trip_charges(t, t)

    def session_summary(self) -> str:
        n = len(self.trades)
        g = sum(t.pnl_gross for t in self.trades)
        c = sum(t.charges_total for t in self.trades)
        net = sum(t.pnl_net for t in self.trades)
        wins = sum(1 for t in self.trades if t.pnl_net > 0)
        lines = [
            "=== Session P&L (charges applied at each exit) ===",
            f"Trades / wins     : {n} / {wins}",
            f"Gross P&L         : Rs {g:+.2f}",
            f"Charges (all legs): Rs {c:.2f}",
            f"Net P&L           : Rs {net:+.2f}",
            f"Capital now       : Rs {self.risk.capital:.2f}",
        ]
        if self.trades:
            path = self.journal_dir / f"transactions_{datetime.now(IST).strftime('%Y-%m-%d')}.csv"
            lines.append(f"Transactions CSV  : {path}")
        return "\n".join(lines)
