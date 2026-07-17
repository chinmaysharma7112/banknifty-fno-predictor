"""
Path B: backfill FII/DII cash nets into data/macro/fii_dii_daily.csv.

Freeze-safe: data coverage only — does not touch LGBM params or trading gates.

Sources (merged, keep='last' by date):
  1. Existing cache (current short window)
  2. Optional --archive CSV(s) with columns date,fii_net,dii_net (or buy/sell)
  3. Public mirrors (Mr Chartist / GitHub history) — typically recent months only
  4. Moneycontrol SSR cash table (short window)
  5. NSE live fiidiiTradeReact (latest session)

For >=2015 continuous history you MUST supply --archive pointing at audited
NSE/SEBI-derived daily cash nets. Public APIs alone do not currently expose
that depth.
"""

from __future__ import annotations

import argparse
import json
import re
import ssl
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fii_dii import FII_DII_CACHE, _normalize, fetch_fii_dii

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}
CTX = ssl.create_default_context()


def _load_archive_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    out = _normalize(raw)
    if out.empty:
        # try common moneycontrol-ish columns
        cols = {c.lower().strip(): c for c in raw.columns}
        rename = {}
        for want, cands in {
            "date": ("date", "Date", "trade_date"),
            "fii_net": ("fii_net", "FII Net", "fiiNet", "FII/FPI Net"),
            "dii_net": ("dii_net", "DII Net", "diiNet"),
            "fii_buy": ("fii_buy", "fiiPurchase", "FII Purchase"),
            "fii_sell": ("fii_sell", "fiiSales", "FII Sales"),
            "dii_buy": ("dii_buy", "diiPurchase", "DII Purchase"),
            "dii_sell": ("dii_sell", "diiSale", "DII Sales"),
        }.items():
            for c in cands:
                if c in raw.columns:
                    rename[c] = want
                    break
                if c.lower() in cols:
                    rename[cols[c.lower()]] = want
                    break
        raw = raw.rename(columns=rename)
        out = _normalize(raw)
    print(f"  archive {path}: rows={len(out)}")
    return out


def _fetch_moneycontrol_cash() -> pd.DataFrame:
    url = "https://www.moneycontrol.com/markets/fii-dii-data/cash/"
    req = urllib.request.Request(url, headers=UA)
    html = urllib.request.urlopen(req, timeout=40, context=CTX).read().decode(
        "utf-8", "replace"
    )
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, flags=re.S)
    if not m:
        print("  moneycontrol: no __NEXT_DATA__")
        return pd.DataFrame(columns=["date", "fii_net", "dii_net"])
    data = json.loads(m.group(1))
    rows = (
        data.get("props", {})
        .get("pageProps", {})
        .get("FiiDiiData", {})
        .get("fiiDiiData", [])
    )
    if not rows:
        return pd.DataFrame(columns=["date", "fii_net", "dii_net"])

    def num(x: object) -> float:
        return float(str(x).replace(",", "").replace("−", "-").strip() or "nan")

    recs = []
    for r in rows:
        recs.append(
            {
                "date": r.get("date"),
                "fii_net": num(r.get("fiiNet")),
                "dii_net": num(r.get("diiNet")),
            }
        )
    out = _normalize(pd.DataFrame(recs))
    print(f"  moneycontrol cash SSR: rows={len(out)}")
    return out


def _coverage(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"rows": 0, "start": None, "end": None, "span_years": 0.0}
    start = pd.to_datetime(df["date"]).min()
    end = pd.to_datetime(df["date"]).max()
    years = (end - start).days / 365.25
    return {
        "rows": int(len(df)),
        "start": str(start.date()),
        "end": str(end.date()),
        "span_years": round(float(years), 2),
        "null_fii": int(df["fii_net"].isna().sum()),
        "null_dii": int(df["dii_net"].isna().sum()),
    }


def merge_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [f for f in frames if f is not None and not f.empty]
    if not parts:
        return pd.DataFrame(columns=["date", "fii_net", "dii_net"])
    out = (
        pd.concat(parts, ignore_index=True)
        .dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Path B FII/DII cash backfill")
    parser.add_argument(
        "--archive",
        action="append",
        default=[],
        help="Path to historical CSV (repeatable). Required for >=2015 depth.",
    )
    parser.add_argument(
        "--min-start",
        default="2015-01-01",
        help="Success gate: combined series should start on/before this date",
    )
    parser.add_argument(
        "--out",
        default=str(FII_DII_CACHE),
        help="Output CSV path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write; only print coverage",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []

    if out_path.exists():
        cur = _normalize(pd.read_csv(out_path, parse_dates=["date"]))
        print(f"current cache: {_coverage(cur)}")
        frames.append(cur)
    else:
        print("current cache: missing")

    print("fetching public mirrors …")
    frames.append(fetch_fii_dii(cache=out_path))

    print("fetching moneycontrol cash SSR …")
    try:
        frames.append(_fetch_moneycontrol_cash())
    except Exception as exc:
        print(f"  moneycontrol failed: {exc}")

    for ap in args.archive:
        frames.append(_load_archive_csv(Path(ap)))

    combined = merge_frames(frames)
    cov = _coverage(combined)
    print("combined:", cov)

    min_start = pd.Timestamp(args.min_start)
    starts_ok = (
        combined["date"].min() <= min_start if not combined.empty else False
    )
    null_ok = (
        int(combined[["fii_net", "dii_net"]].isna().sum().sum()) == 0
        if not combined.empty
        else False
    )

    if not starts_ok:
        print(
            f"GATE FAIL: series starts {_coverage(combined).get('start')} "
            f"(need on/before {args.min_start}). "
            "Provide --archive with audited NSE/SEBI daily cash history."
        )
    if not null_ok:
        print("GATE WARN: null nets present after merge")

    if args.dry_run:
        print("dry-run: not writing")
        return

    if combined.empty:
        raise SystemExit("No FII/DII rows to write")

    # Soft write even if gate fails — preserves whatever coverage we have;
    # baseline re-run remains honest via coverage JSON.
    combined.to_csv(out_path, index=False)
    print(f"wrote {out_path} rows={len(combined)}")
    if starts_ok and null_ok:
        print("GATE PASS: ready for full-panel catalyst re-run")
    else:
        print(
            "GATE INCOMPLETE: do NOT claim Path B success until --archive "
            f"extends coverage to {args.min_start}+"
        )


if __name__ == "__main__":
    main()
