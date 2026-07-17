#!/usr/bin/env python3
"""Warm on-disk Kite instruments cache used by src.kite_client._instruments."""

from __future__ import annotations

import csv
import gzip
import io
import os
import pickle
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import OUTPUT_DIR  # noqa: E402

ENV = ROOT / ".env"
CACHE = OUTPUT_DIR / "cache"


def _env(key: str) -> str:
    if not ENV.exists():
        return os.environ.get(key, "")
    text = ENV.read_text(encoding="utf-8")
    m = re.search(rf"^{re.escape(key)}=(.*)$", text, re.M)
    if not m:
        return os.environ.get(key, "")
    return m.group(1).strip().strip('"').strip("'")


def _parse_row(row: dict) -> dict:
    exp = row.get("expiry") or ""
    expiry: date | None
    try:
        expiry = datetime.strptime(exp, "%Y-%m-%d").date() if exp else None
    except Exception:
        expiry = None
    return {
        "instrument_token": int(row["instrument_token"]),
        "exchange_token": int(float(row.get("exchange_token") or 0)),
        "tradingsymbol": row["tradingsymbol"],
        "name": row.get("name") or "",
        "last_price": float(row.get("last_price") or 0),
        "expiry": expiry,
        "strike": float(row.get("strike") or 0),
        "tick_size": float(row.get("tick_size") or 0.05),
        "lot_size": int(float(row.get("lot_size") or 1)),
        "instrument_type": row.get("instrument_type") or "",
        "segment": row.get("segment") or "",
        "exchange": row.get("exchange") or "",
    }


def fetch_exchange(exchange: str, api: str, tok: str) -> list[dict]:
    url = f"https://api.kite.trade/instruments/{exchange}"
    req = urllib.request.Request(
        url,
        headers={
            "X-Kite-Version": "3",
            "Authorization": f"token {api}:{tok}",
            "User-Agent": "banknifty-sec-predictor",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    if raw[:2] == b"\x1f\x8b":
        text = gzip.decompress(raw).decode("utf-8")
    else:
        text = raw.decode("utf-8", errors="replace")
    return [_parse_row(row) for row in csv.DictReader(io.StringIO(text))]


def main() -> int:
    api = _env("KITE_API_KEY")
    tok = _env("KITE_ACCESS_TOKEN")
    if not api or not tok:
        print("missing KITE creds in .env")
        return 1
    CACHE.mkdir(parents=True, exist_ok=True)
    day = datetime.now().strftime("%Y-%m-%d")
    for exchange in ("NFO", "NSE"):
        path = CACHE / f"instruments_{exchange}_{day}.pkl"
        for attempt in range(12):
            try:
                print(f"fetch {exchange} attempt {attempt + 1}/12 ...", flush=True)
                data = fetch_exchange(exchange, api, tok)
                path.write_bytes(pickle.dumps(data))
                print(f"cached {len(data)} -> {path}", flush=True)
                break
            except Exception as exc:
                wait = 45 + attempt * 20
                print(f"  fail: {exc}; sleep {wait}s", flush=True)
                time.sleep(wait)
        else:
            print(f"FAILED {exchange}")
            return 1
        time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
