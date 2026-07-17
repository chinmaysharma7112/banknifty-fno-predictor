"""Merge Dropbox BANKNIFTY + aeron7 bank stocks into one pipeline dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import AUX_BANK_SYMBOLS, DATA_DIR, PRIMARY_BANK_SYMBOLS, PUBLIC_DIR, TARGET_SYMBOL
from src.aeron7_loader import (
    AERON7_DIR,
    AERON7_SYMBOL_MAP,
    _iter_symbol_files,
    _parse_aeron7_file,
    ensure_repo,
)
from src.drive_loader import DEFAULT_DRIVE_MINUTE_DIR, merge_drive_into_existing
from src.dropbox_loader import DROPBOX_DIR, _parse_file as parse_dropbox_file
from src.kite_client import DEFAULT_KITE_HISTORY
from src.tick_loader import DEFAULT_BNF_1M_CSV, DEFAULT_TICK_CSV, merge_external_bnf_into_existing

MERGED_DIR = DATA_DIR / "merged"
BANK_AERON7_SYMBOLS = [s for s in AERON7_SYMBOL_MAP if s != "BANKNIFTY"]
KITE_MAX_1MIN = DATA_DIR / "kite" / "history_max_1min.csv"


def _dropbox_bnf_files(root: Path, years: list[int] | None) -> list[Path]:
    files = [
        f
        for f in root.rglob("*BNF.txt")
        if "BNF" in f.name.upper()
        and "Consolidated" not in str(f)
        and "NIFTY" not in f.name.replace("BNF", "").replace("BANK", "")
    ]
    files = sorted(set(files))
    if years:
        files = [f for f in files if any(f"/{y}/" in str(f).replace("\\", "/") or f"\\{y}\\" in str(f) for y in years)]
    return files


def load_dropbox_banknifty(
    root: Path | None = None,
    years: list[int] | None = None,
) -> pd.DataFrame:
    root = root or DROPBOX_DIR
    files = _dropbox_bnf_files(root, years)
    if not files:
        raise RuntimeError(f"No Dropbox BNF files under {root}")
    parts = [parse_dropbox_file(f, TARGET_SYMBOL) for f in files]
    parts = [p for p in parts if not p.empty]
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates(subset=["timestamp", "symbol"], keep="last").sort_values("timestamp")


def load_aeron7_banks(
    repo_root: Path,
    years: list[int] | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for aeron_sym in BANK_AERON7_SYMBOLS:
        pipeline_sym = AERON7_SYMBOL_MAP[aeron_sym]
        files = _iter_symbol_files(repo_root, aeron_sym, years)
        if not files:
            print(f"    {aeron_sym}: 0 day-files", flush=True)
            continue
        parts = []
        for i, f in enumerate(files):
            parts.append(_parse_aeron7_file(f, pipeline_sym))
            if (i + 1) % 100 == 0:
                print(f"    {aeron_sym}: {i+1}/{len(files)} files...", flush=True)
        parts = [p for p in parts if not p.empty]
        if not parts:
            continue
        sym_df = pd.concat(parts, ignore_index=True)
        sym_df = sym_df.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
        frames.append(sym_df.sort_values("timestamp"))
        print(f"    {aeron_sym}: {len(sym_df):,} rows from {len(files)} files", flush=True)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])


def audit_merged(df: pd.DataFrame) -> dict:
    """Return coverage stats for adequacy check."""
    if df.empty:
        return {"ok": False, "reason": "empty dataset"}

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    stats: dict = {"symbols": {}, "ok": True, "issues": []}

    for sym in sorted(df["symbol"].unique()):
        sub = df.loc[df["symbol"] == sym].sort_values("timestamp")
        per_day = sub.groupby(sub["timestamp"].dt.date).size()
        stats["symbols"][sym] = {
            "rows": int(len(sub)),
            "days": int(per_day.count()),
            "start": str(sub["timestamp"].min()),
            "end": str(sub["timestamp"].max()),
            "bars_per_day_median": float(per_day.median()) if len(per_day) else 0,
            "bars_per_day_min": int(per_day.min()) if len(per_day) else 0,
            "incomplete_days_lt300": int((per_day < 300).sum()),
        }

    # Overlap window where all symbols have data
    sym_sets = []
    for sym in [TARGET_SYMBOL, *PRIMARY_BANK_SYMBOLS]:
        if sym in df["symbol"].values:
            s = df.loc[df["symbol"] == sym, "timestamp"]
            sym_sets.append((sym, s.min(), s.max()))

    if len(sym_sets) >= 2:
        overlap_start = max(t[1] for t in sym_sets)
        overlap_end = min(t[2] for t in sym_sets)
        stats["overlap_start"] = str(overlap_start)
        stats["overlap_end"] = str(overlap_end)
        overlap_days = (
            df.loc[
                (df["timestamp"] >= overlap_start) & (df["timestamp"] <= overlap_end),
                "timestamp",
            ]
            .dt.date.nunique()
        )
        stats["overlap_trading_days"] = int(overlap_days)
    else:
        stats["issues"].append("Fewer than 2 symbols loaded")
        stats["ok"] = False

    required = {TARGET_SYMBOL, *PRIMARY_BANK_SYMBOLS}
    present = set(df["symbol"].unique())
    missing = required - present
    if missing:
        stats["issues"].append(f"Missing symbols: {sorted(missing)}")
        stats["ok"] = False

    stats["aux_banks_present"] = sorted(set(present) & set(AUX_BANK_SYMBOLS))

    # 2-min model needs ~375 bars/day and multi-year overlap
    bnf = stats["symbols"].get(TARGET_SYMBOL, {})
    if bnf.get("bars_per_day_median", 0) < 300:
        stats["issues"].append("BANKNIFTY median bars/day below 300")
    if bnf.get("days", 0) < 500:
        stats["issues"].append("BANKNIFTY fewer than 500 trading days")
    if stats.get("overlap_trading_days", 0) < 500:
        stats["issues"].append("Aligned overlap < 500 trading days across symbols")

    if stats["issues"]:
        stats["ok"] = False

    stats["total_rows"] = int(len(df))
    return stats


def format_audit(stats: dict) -> str:
    lines = ["=" * 60, "MERGED DATA ADEQUACY REPORT", "=" * 60]
    if not stats.get("symbols"):
        lines.append("No data loaded.")
        return "\n".join(lines)

    lines.append(f"Total rows: {stats.get('total_rows', 0):,}")
    if "overlap_start" in stats:
        lines.append(f"Aligned overlap: {stats['overlap_start']} -> {stats['overlap_end']}")
        lines.append(f"Overlap trading days: {stats.get('overlap_trading_days', 0):,}")

    lines.append(f"Aux banks from drive: {len(stats.get('aux_banks_present', []))}")
    lines.append("")
    for sym, s in stats["symbols"].items():
        lines.append(
            f"  {sym}: {s['rows']:,} rows | {s['days']:,} days | "
            f"median {s['bars_per_day_median']:.0f} bars/day | "
            f"{s['start'][:10]} .. {s['end'][:10]}"
        )

    lines.append("")
    if stats.get("ok"):
        lines.append("VERDICT: SUFFICIENT for 2-minute model backtesting")
    else:
        lines.append("VERDICT: NEEDS MORE DATA")
        for issue in stats.get("issues", []):
            lines.append(f"  - {issue}")

    lines.append("=" * 60)
    return "\n".join(lines)


def merge_kite_preferring(
    existing_csv: Path | str,
    kite_csv: Path | str | None = None,
    output_path: Path | str | None = None,
) -> Path:
    """
    Overlay Kite 1-min history onto an existing merged CSV.
    On (timestamp, symbol) conflicts, Kite rows win (keep='last' after kite).
    """
    existing_csv = Path(existing_csv)
    kite_csv = Path(kite_csv) if kite_csv else (
        KITE_MAX_1MIN if KITE_MAX_1MIN.exists() else DEFAULT_KITE_HISTORY
    )
    output_path = Path(output_path) if output_path else existing_csv

    if not kite_csv.exists():
        print(f"  Kite file missing ({kite_csv}) — skip overlay", flush=True)
        return existing_csv

    print(f"  Loading existing: {existing_csv}", flush=True)
    base = pd.read_csv(existing_csv, parse_dates=["timestamp"])
    print(f"    rows={len(base):,} syms={base['symbol'].nunique()}", flush=True)

    print(f"  Loading Kite (priority): {kite_csv}", flush=True)
    kite = pd.read_csv(kite_csv, parse_dates=["timestamp"])
    # Align columns
    cols = [
        "timestamp",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "oi",
        "iv",
        "bid",
        "ask",
        "spot",
    ]
    for c in cols:
        if c not in base.columns:
            base[c] = pd.NA
        if c not in kite.columns:
            kite[c] = pd.NA
    base = base[cols]
    kite = kite[cols]

    before = len(base)
    # Order: other sources first, Kite last → drop_duplicates keep last = Kite wins
    combined = pd.concat([base, kite], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    combined = combined.sort_values(["timestamp", "symbol"])
    replaced = before + len(kite) - len(combined)
    print(
        f"  Overlay done: base={before:,} + kite={len(kite):,} -> {len(combined):,} "
        f"(~{replaced:,} conflicts resolved in favor of Kite)",
        flush=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    print(f"  Saved: {output_path}", flush=True)
    return output_path


def merge_all(
    years: list[int] | None = None,
    clone_aeron7: bool = True,
    output_dir: Path | None = None,
    drive_root: Path | str | None = DEFAULT_DRIVE_MINUTE_DIR,
    tick_csv: Path | str | None = None,
    kite_csv: Path | str | None = None,
    skip_kite: bool = False,
) -> tuple[Path, dict]:
    """
    Build single combined CSV:
      - BANKNIFTY from Dropbox (2012-2023)
      - banks from aeron7 / drive / external
      - Kite overlay LAST (Kite wins on any timestamp+symbol conflict)
    """
    years = years or list(range(2012, 2024))
    output_dir = output_dir or MERGED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1/3: Loading Dropbox BANKNIFTY 1-min...", flush=True)
    bnf = load_dropbox_banknifty(years=years)
    print(
        f"  BANKNIFTY: {len(bnf):,} rows ({bnf['timestamp'].min()} -> {bnf['timestamp'].max()})",
        flush=True,
    )

    repo_dir = AERON7_DIR
    if clone_aeron7 and not (repo_dir / ".git").exists():
        print(f"Step 2/3: Cloning aeron7 bank stocks ({years[0]}-{years[-1]})...", flush=True)
        ensure_repo(repo_dir, years=years)
    elif clone_aeron7 and (repo_dir / ".git").exists():
        print(f"Step 2/3: Updating aeron7 sparse checkout...", flush=True)
        import subprocess
        subprocess.run(
            ["git", "-C", str(repo_dir), "sparse-checkout", "set", *[str(y) for y in years]],
            check=False,
        )
        subprocess.run(["git", "-C", str(repo_dir), "pull"], check=False)

    if not repo_dir.exists() or not any(repo_dir.iterdir()):
        fallback = DATA_DIR / "aeron7-repo-test"
        if fallback.exists():
            repo_dir = fallback
            print(f"  Using fallback repo: {repo_dir}", flush=True)

    print("Step 2/3: Loading aeron7 bank stocks...", flush=True)
    banks = load_aeron7_banks(repo_dir, years=years)
    print(f"  Banks: {len(banks):,} rows" if not banks.empty else "  Banks: none (BNF-only merge)", flush=True)

    print("Step 3/3: Merging...", flush=True)
    frames = [bnf]
    if not banks.empty:
        frames.append(banks)

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    combined = combined.drop_duplicates(subset=["timestamp", "symbol"], keep="last")

    out = output_dir / "combined_fno_1min.csv"
    combined.to_csv(out, index=False)

    # Step 4: add NEW banks from downloaded drive (skip overlapping core 5)
    drive_path = Path(drive_root) if drive_root else None
    if drive_path and drive_path.exists():
        print("Step 4/6: Adding new banks from Google Drive minute data...", flush=True)
        out = merge_drive_into_existing(out, drive_root=drive_path, output_path=out)
        combined = pd.read_csv(out)
        combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    else:
        print("Step 4/6: Drive minute folder not found — skipping extra banks", flush=True)

    # Step 5: extend BANKNIFTY from external minute files
    sources = [DEFAULT_TICK_CSV, DEFAULT_BNF_1M_CSV]
    if tick_csv:
        extra = Path(tick_csv)
        if extra not in sources:
            sources.append(extra)
    found = [p for p in sources if p.exists()]
    if found:
        print("Step 5/6: Extending BANKNIFTY from external files...", flush=True)
        out = merge_external_bnf_into_existing(out, sources=found, output_path=out)
        combined = pd.read_csv(out)
        combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    else:
        print("Step 5/6: No external BNF CSVs found — skipping extension", flush=True)

    # Step 6: Kite overlay — ALWAYS last so Kite wins conflicts
    if not skip_kite:
        print("Step 6/6: Overlay Kite (priority on conflicts)...", flush=True)
        out = merge_kite_preferring(out, kite_csv=kite_csv, output_path=out)
        combined = pd.read_csv(out, parse_dates=["timestamp"])
    else:
        print("Step 6/6: Kite overlay skipped", flush=True)
        combined = pd.read_csv(out, parse_dates=["timestamp"])

    stats = audit_merged(combined)
    report_path = output_dir / "adequacy_report.txt"
    report_path.write_text(format_audit(stats), encoding="utf-8")

    print(f"\nSaved merged file: {out}")
    print(format_audit(stats))
    return out, stats


def merge_kite_only_overlay(
    existing_csv: Path | str | None = None,
    kite_csv: Path | str | None = None,
) -> tuple[Path, dict]:
    """Fast path: overlay Kite onto existing combined_fno_1min.csv (no re-fetch)."""
    existing = Path(existing_csv) if existing_csv else MERGED_DIR / "combined_fno_1min.csv"
    if not existing.exists():
        raise FileNotFoundError(f"Missing {existing} — run full merge_all first")
    print("Kite-priority overlay onto existing merge...", flush=True)
    out = merge_kite_preferring(existing, kite_csv=kite_csv, output_path=existing)
    combined = pd.read_csv(out, parse_dates=["timestamp"])
    stats = audit_merged(combined)
    report_path = MERGED_DIR / "adequacy_report.txt"
    report_path.write_text(format_audit(stats), encoding="utf-8")
    print(format_audit(stats))
    return out, stats
