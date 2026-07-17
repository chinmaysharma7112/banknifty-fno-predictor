"""One-shot: download NFO instruments and cache BANKNIFTY CE/PE to disk."""
from __future__ import annotations

import csv
import gzip
import io
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
OUT = ROOT / "data" / "kite" / "instruments_bnf_opt.joblib"


def _env(key: str) -> str:
    text = ENV.read_text(encoding="utf-8")
    m = re.search(rf"^{re.escape(key)}=(.*)$", text, re.M)
    if not m:
        return ""
    return m.group(1).strip().strip('"').strip("'")


def main() -> None:
    api = _env("KITE_API_KEY")
    tok = _env("KITE_ACCESS_TOKEN")
    print("creds", bool(api), bool(tok))
    for attempt in range(10):
        try:
            req = urllib.request.Request(
                "https://api.kite.trade/instruments/NFO",
                headers={
                    "X-Kite-Version": "3",
                    "Authorization": f"token {api}:{tok}",
                    "User-Agent": "bnf-pred",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read()
            if raw[:2] == b"\x1f\x8b":
                text = gzip.decompress(raw).decode("utf-8")
            else:
                text = raw.decode("utf-8", errors="replace")
            rows = list(csv.DictReader(io.StringIO(text)))
            out = []
            for i in rows:
                if (
                    i.get("name") == "BANKNIFTY"
                    and i.get("instrument_type") in ("CE", "PE")
                    and i.get("segment") == "NFO-OPT"
                ):
                    exp = i.get("expiry") or ""
                    try:
                        ed = datetime.strptime(exp, "%Y-%m-%d").date() if exp else None
                    except Exception:
                        ed = None
                    out.append(
                        {
                            "instrument_token": int(i["instrument_token"]),
                            "tradingsymbol": i["tradingsymbol"],
                            "name": i["name"],
                            "expiry": ed,
                            "strike": float(i["strike"] or 0),
                            "lot_size": int(float(i["lot_size"] or 15)),
                            "instrument_type": i["instrument_type"],
                            "segment": i["segment"],
                            "exchange": i.get("exchange", "NFO"),
                            "tick_size": float(i.get("tick_size") or 0.05),
                        }
                    )
            OUT.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(out, OUT)
            print("cached", len(out), "->", OUT)
            return
        except Exception as exc:
            wait = 30 + attempt * 15
            print(f"attempt {attempt+1} {type(exc).__name__}: {exc}; sleep {wait}s")
            time.sleep(wait)
    raise SystemExit("failed to cache instruments")


if __name__ == "__main__":
    main()
