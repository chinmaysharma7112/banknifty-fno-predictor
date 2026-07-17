"""Fast bank data extension — local aeron7 + Yahoo (no large HF downloads)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import ALL_BANK_SYMBOLS, DATA_DIR, TARGET_SYMBOL
from src.aeron7_loader import _parse_aeron7_file
from src.fetch_public_data import fetch_symbol

MERGED_DIR = DATA_DIR / "merged"
DEFAULT_MERGED = MERGED_DIR / "combined_fno_1min.csv"
AERON7_FALLBACK = DATA_DIR / "aeron7-repo-test"

# aeron7 filename -> pipeline symbol (banks only)
AERON7_BANK_MAP: dict[str, str] = {
    "HDFCBANK": "HDFCBANK_FUT",
    "ICICIBANK": "ICICIBANK_FUT",
    "SBIN": "SBIN_FUT",
    "KOTAKBANK": "KOTAKBANK_FUT",
    "AXISBANK": "AXISBANK_FUT",
    "PNB": "PNB_FUT",
    "CANBK": "CANBK_FUT",
    "FEDERALBNK": "FEDERALBNK_FUT",
    "INDUSINDBK": "INDUSINDBK_FUT",
    "BANDHANBNK": "BANDHANBNK_FUT",
}

YAHOO_BANK_TICKERS: dict[str, str] = {
    "HDFCBANK_FUT": "HDFCBANK.NS",
    "ICICIBANK_FUT": "ICICIBANK.NS",
    "SBIN_FUT": "SBIN.NS",
    "KOTAKBANK_FUT": "KOTAKBANK.NS",
    "AXISBANK_FUT": "AXISBANK.NS",
    "PNB_FUT": "PNB.NS",
    "CANBK_FUT": "CANBK.NS",
    "FEDERALBNK_FUT": "FEDERALBNK.NS",
    "YESBANK_FUT": "YESBANK.NS",
    "AUBANK_FUT": "AUBANK.NS",
    "INDUSINDBK_FUT": "INDUSINDBK.NS",
    "IDFCFIRSTB_FUT": "IDFCFIRSTB.NS",
    "BANDHANBNK_FUT": "BANDHANBNK.NS",
    "MAHABANK_FUT": "MAHABANK.NS",
    TARGET_SYMBOL: "^NSEBANK",
}


def _iter_aeron7_bank_files(repo_root: Path, aeron_symbol: str, years: list[int]) -> list[Path]:
    files: list[Path] = []
    for year in years:
        year_dir = repo_root / str(year)
        if year_dir.exists():
            files.extend(year_dir.rglob(f"{aeron_symbol}.txt"))
    return sorted(set(files))


def load_aeron7_banks_local(
    repo_root: Path | None = None,
    years: list[int] | None = None,
) -> pd.DataFrame:
    """Load bank rows from local aeron7 checkout (fast, no git pull)."""
    repo_root = repo_root or AERON7_FALLBACK
    years = years or [2023]
    if not repo_root.exists():
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for aeron_sym, pipeline_sym in AERON7_BANK_MAP.items():
        files = _iter_aeron7_bank_files(repo_root, aeron_sym, years)
        if not files:
            continue
        parts = [_parse_aeron7_file(f, pipeline_sym) for f in files]
        parts = [p for p in parts if not p.empty]
        if not parts:
            continue
        sym_df = pd.concat(parts, ignore_index=True)
        sym_df = sym_df.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
        frames.append(sym_df.sort_values("timestamp"))
        print(
            f"  aeron7 {pipeline_sym}: {len(sym_df):,} rows "
            f"({sym_df['timestamp'].min().date()} .. {sym_df['timestamp'].max().date()})",
            flush=True,
        )

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])


def load_yahoo_banks_recent(days: int = 7) -> pd.DataFrame:
    """Fetch recent 1-min bank cash proxies from Yahoo (free, ~1-2 min)."""
    frames: list[pd.DataFrame] = []
    for sym in ALL_BANK_SYMBOLS:
        if sym not in YAHOO_BANK_TICKERS:
            continue
        print(f"  Yahoo {sym}...", flush=True)
        try:
            part = fetch_symbol(sym, days=days, interval="1m")
            if not part.empty:
                frames.append(part)
                print(f"    {len(part):,} rows", flush=True)
        except Exception as exc:
            print(f"    skip: {exc}", flush=True)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])


def append_new_rows(existing: pd.DataFrame, new_rows: pd.DataFrame, label: str) -> pd.DataFrame:
    if new_rows.empty:
        print(f"  {label}: nothing to add.")
        return existing

    keys = existing[["timestamp", "symbol"]].drop_duplicates()
    new_rows = new_rows.merge(keys, on=["timestamp", "symbol"], how="left", indicator=True)
    new_rows = new_rows.loc[new_rows["_merge"] == "left_only"].drop(columns="_merge")
    if new_rows.empty:
        print(f"  {label}: all rows already present.")
        return existing

    combined = pd.concat([existing, new_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="first")
    combined = combined.sort_values(["timestamp", "symbol"])
    print(f"  {label}: +{len(new_rows):,} rows")
    return combined


def extend_banks_fast(
    merged_path: Path | None = None,
    aeron_years: list[int] | None = None,
    yahoo_days: int = 7,
    use_aeron7: bool = True,
    use_yahoo: bool = True,
) -> Path:
    """
    Extend bank symbols without slow bulk downloads.
    - aeron7 local: historical 1-min (e.g. Jan 2023) for ~10 banks
    - Yahoo: last 7 days 1-min for all 14 banks
    """
    merged_path = merged_path or DEFAULT_MERGED
    existing = pd.read_csv(merged_path)
    existing["timestamp"] = pd.to_datetime(existing["timestamp"])

    if use_aeron7:
        print("Step 1: Local aeron7 banks...")
        aeron_rows = load_aeron7_banks_local(years=aeron_years or [2023])
        existing = append_new_rows(existing, aeron_rows, "aeron7")

    if use_yahoo:
        print(f"Step 2: Yahoo recent banks ({yahoo_days} days)...")
        yahoo_rows = load_yahoo_banks_recent(days=yahoo_days)
        existing = append_new_rows(existing, yahoo_rows, "yahoo")

    existing.to_csv(merged_path, index=False)
    print(f"Saved: {merged_path} ({len(existing):,} rows)")

    for sym in sorted(existing["symbol"].unique()):
        if sym == TARGET_SYMBOL:
            continue
        sub = existing.loc[existing["symbol"] == sym, "timestamp"]
        print(f"  {sym}: -> {sub.max().date()}")

    return merged_path
