"""Quick offline checks for sticky policy / risk / VIX (no Kite)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paper import PaperEngine
from src.policy import Position, RiskState, decide
from src.recorder import ParquetRecorder
from src.signals_sec import HorizonVote


def _votes(short: str, mid5: str, longer: str) -> dict[int, HorizonVote]:
    out = {}
    for h in (2, 5, 10, 20, 30):
        if h == 2:
            v = short
        elif h == 5:
            v = mid5
        else:
            v = longer
        out[h] = HorizonVote(h, v, 0.001 if v == "BUY" else -0.001, 0.5 if v == "BUY" else -0.5)
    return out


def main() -> None:
    quotes = {
        "CE_0": {"ltp": 200.0, "bid": 198.0, "ask": 202.0, "oi": 5000},
        "PE_0": {"ltp": 180.0, "bid": 178.0, "ask": 182.0, "oi": 5000},
    }
    risk = RiskState()
    now = time.time()

    d = decide(_votes("SELL", "BUY", "BUY"), None, risk, quotes, now, dry_run=True)
    assert d.action == "ENTER_CE", d

    pos = Position("CE", "CE_0", 200.0, now, 15, 1)
    # Plan: 2s SELL but 5s+ BUY → HOLD
    d = decide(_votes("SELL", "BUY", "BUY"), pos, risk, quotes, now, dry_run=True)
    assert d.action == "HOLD" and d.reason == "short_vs_5s_plus_sticky", d

    # 5s BUY alone can sticky-hold even if 10s+ FLAT-ish: use BUY on 5s+, FLAT entry longer
    # with all 5s+ BUY and short SELL
    d = decide(_votes("SELL", "BUY", "BUY"), pos, risk, quotes, now, dry_run=True)
    assert d.action == "HOLD", d

    quotes["CE_0"] = {"ltp": 170.0, "bid": 169.0, "ask": 171.0, "oi": 5000}
    d = decide(_votes("BUY", "BUY", "BUY"), pos, risk, quotes, now, dry_run=True)
    assert d.action == "EXIT" and d.reason == "stop_loss", d

    quotes["CE_0"] = {"ltp": 195.0, "bid": 194.0, "ask": 196.0, "oi": 5000}
    d = decide(_votes("BUY", "SELL", "SELL"), pos, risk, quotes, now, dry_run=True)
    assert d.action == "EXIT" and d.reason == "longer_flip", d

    # VIX gate (fresh risk — prior stop left cooldown on shared risk)
    risk2 = RiskState()
    d = decide(_votes("BUY", "BUY", "BUY"), None, risk2, quotes, now, dry_run=True, vix=35.0)
    assert d.action == "BLOCKED" and "vix" in d.reason, d

    eng = PaperEngine()
    eng.apply(
        decide(_votes("BUY", "BUY", "BUY"), None, eng.risk, quotes, now, dry_run=True, vix=14.0),
        quotes,
        now,
    )
    assert eng.position is not None
    quotes["CE_0"] = {"ltp": 170.0, "bid": 169.0, "ask": 171.0, "oi": 5000}
    eng.apply(
        decide(_votes("BUY", "BUY", "BUY"), eng.position, eng.risk, quotes, now, dry_run=True),
        quotes,
        now,
    )
    assert eng.position is None and len(eng.trades) == 1
    assert eng.trades[0].charges_total > 0
    assert eng.trades[0].pnl_gross != eng.trades[0].pnl_net

    # chain snapshot writes
    rec = ParquetRecorder(root=ROOT / "data" / "record")
    rec.record_chain_snapshot(
        quotes,
        {
            "CE_0": {"tradingsymbol": "T", "strike": 52000, "type": "CE", "offset": 0},
            "PE_0": {"tradingsymbol": "U", "strike": 52000, "type": "PE", "offset": 0},
        },
        spot=52000.0,
        vix=14.0,
    )
    rec.flush()

    print("policy_checks_ok")


if __name__ == "__main__":
    main()
