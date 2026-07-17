"""Probe which Jul 10 OTM options fit Rs 1000 capital."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kite_client import get_kite
from src.kite_options import _load_bnf_options

k = get_kite()
opts = _load_bnf_options(k)
expiry = datetime(2026, 7, 28).date()
start = datetime(2026, 7, 10, 9, 15)
end = datetime(2026, 7, 10, 15, 30)

# CE OTM high strikes, PE OTM low strikes (spot ~58k)
pairs: list[tuple[float, str]] = []
for strike in range(59000, 63000, 100):
    pairs.append((strike, "CE"))
for strike in range(53000, 57000, 100):
    pairs.append((strike, "PE"))

print("Probing OTM premiums on 2026-07-10 for Rs1000 fit...")
fits = []
for strike, ot in pairs:
    matches = [
        i
        for i in opts
        if i["expiry"] == expiry
        and float(i["strike"]) == float(strike)
        and i["instrument_type"] == ot
    ]
    if not matches:
        continue
    tok = int(matches[0]["instrument_token"])
    sym = matches[0]["tradingsymbol"]
    try:
        candles = k.historical_data(tok, start, end, interval="minute", oi=True)
    except Exception as exc:
        print(f"  fail {sym}: {exc}")
        time.sleep(0.3)
        continue
    if not candles:
        time.sleep(0.2)
        continue
    row = candles[0]
    for c in candles:
        ts = c["date"]
        if getattr(ts, "hour", None) == 10 and getattr(ts, "minute", None) == 0:
            row = c
            break
    px = float(row["close"])
    cost = px * 15
    oi = row.get("oi")
    if cost <= 950:
        fits.append((sym, px, cost, oi))
        print(f"FIT {sym} @ {px:.2f}  lot=Rs{cost:.0f}  oi={oi}")
    elif px <= 120:
        print(f"near {sym} @ {px:.2f}  lot=Rs{cost:.0f}")
    time.sleep(0.3)

print(f"\nTotal fits: {len(fits)}")
for x in fits[:20]:
    print(x)
