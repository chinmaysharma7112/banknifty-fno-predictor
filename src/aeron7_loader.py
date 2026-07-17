"""Load 1-minute data from aeron7/nifty-banknifty-intraday-data GitHub repo."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

from config import BANK_SYMBOLS, DATA_DIR, PUBLIC_DIR, TARGET_SYMBOL

AERON7_REPO_URL = "https://github.com/aeron7/nifty-banknifty-intraday-data.git"
AERON7_DIR = DATA_DIR / "aeron7-repo"

# aeron7 filename (without .txt) -> pipeline symbol
AERON7_SYMBOL_MAP: dict[str, str] = {
    "BANKNIFTY": TARGET_SYMBOL,
    "HDFCBANK": "HDFCBANK_FUT",
    "ICICIBANK": "ICICIBANK_FUT",
    "SBIN": "SBIN_FUT",
    "KOTAKBANK": "KOTAKBANK_FUT",
    "AXISBANK": "AXISBANK_FUT",
}

AERON7_COLUMNS = [
    "symbol_raw",
    "date",
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "oi",
]


def ensure_repo(repo_dir: Path | None = None, years: list[int] | None = None) -> Path:
    """
    Clone aeron7 repo (sparse by year) if not present.
    Full repo is large; sparse checkout keeps download smaller.
    """
    repo_dir = repo_dir or AERON7_DIR
    years = years or [2023]

    if (repo_dir / ".git").exists():
        return repo_dir

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning {AERON7_REPO_URL} (sparse: {years})...")
    print("This may take several minutes on first run.")

    subprocess.run(
        [
            "git",
            "clone",
            "--filter=blob:none",
            "--sparse",
            "--depth",
            "1",
            AERON7_REPO_URL,
            str(repo_dir),
        ],
        check=True,
    )

    sparse_paths = [str(y) for y in years]
    subprocess.run(
        ["git", "-C", str(repo_dir), "sparse-checkout", "set", *sparse_paths],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo_dir), "pull"], check=True)
    return repo_dir


def _parse_aeron7_file(path: Path, pipeline_symbol: str) -> pd.DataFrame:
    """Parse one aeron7 .txt file into pipeline schema."""
    raw = pd.read_csv(
        path,
        header=None,
        names=AERON7_COLUMNS,
        engine="python",
        on_bad_lines="skip",
    )
    if raw.empty:
        return raw

    ts = pd.to_datetime(
        raw["date"].astype(str) + " " + raw["time"].astype(str),
        format="%Y%m%d %H:%M",
        errors="coerce",
    )
    spread = raw["close"] * 0.0002

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": pipeline_symbol,
            "open": pd.to_numeric(raw["open"], errors="coerce"),
            "high": pd.to_numeric(raw["high"], errors="coerce"),
            "low": pd.to_numeric(raw["low"], errors="coerce"),
            "close": pd.to_numeric(raw["close"], errors="coerce"),
            "volume": pd.to_numeric(raw["volume"], errors="coerce").fillna(0),
            "oi": pd.to_numeric(raw["oi"], errors="coerce"),
            "iv": pd.NA,
            "bid": raw["close"] - spread / 2,
            "ask": raw["close"] + spread / 2,
            "spot": raw["close"],
        }
    )
    return out.dropna(subset=["timestamp", "close"]).sort_values("timestamp")


def _iter_symbol_files(repo_root: Path, aeron_symbol: str, years: list[int] | None) -> list[Path]:
    """Find all daily files for one aeron symbol under selected years."""
    fname = f"{aeron_symbol}.txt"
    files: list[Path] = []

    if years:
        roots = [repo_root / str(y) for y in years if (repo_root / str(y)).exists()]
    else:
        roots = [p for p in repo_root.iterdir() if p.is_dir() and p.name.isdigit()]

    for year_dir in roots:
        files.extend(year_dir.rglob(fname))

    return sorted(set(files))


def load_aeron7_combined(
    repo_root: str | Path,
    years: list[int] | None = None,
    symbols: list[str] | None = None,
    output_dir: Path | None = None,
) -> Path:
    """
    Read aeron7 repo and write combined pipeline CSV.

    Source: https://github.com/aeron7/nifty-banknifty-intraday-data
    """
    repo_root = Path(repo_root)
    if not repo_root.exists():
        raise FileNotFoundError(
            f"Repo not found at {repo_root}. Run with --clone first."
        )

    output_dir = output_dir or PUBLIC_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    use_symbols = symbols or list(AERON7_SYMBOL_MAP.keys())
    frames: list[pd.DataFrame] = []

    print(f"Reading aeron7 data from: {repo_root}")
    if years:
        print(f"  Years: {years}")

    for aeron_sym in use_symbols:
        pipeline_sym = AERON7_SYMBOL_MAP.get(aeron_sym)
        if not pipeline_sym:
            continue

        files = _iter_symbol_files(repo_root, aeron_sym, years)
        if not files:
            print(f"  {aeron_sym}: no files found")
            continue

        parts = [_parse_aeron7_file(f, pipeline_sym) for f in files]
        parts = [p for p in parts if not p.empty]
        if not parts:
            print(f"  {aeron_sym}: files found but no parseable rows")
            continue

        symbol_df = pd.concat(parts, ignore_index=True)
        symbol_df = symbol_df.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
        symbol_df = symbol_df.sort_values("timestamp")

        per_path = output_dir / f"{pipeline_sym}.csv"
        symbol_df.to_csv(per_path, index=False)
        frames.append(symbol_df)
        print(f"  {aeron_sym} -> {pipeline_sym}: {len(symbol_df):,} rows ({len(files)} days)")

    if not frames:
        raise RuntimeError("No aeron7 data loaded. Check repo path and year selection.")

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    combined_path = output_dir / "combined_fno_1min.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nCombined: {combined_path} ({len(combined):,} rows)")
    return combined_path


def fetch_aeron7(
    years: list[int] | None = None,
    clone: bool = True,
    repo_dir: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Clone (if needed) and convert aeron7 data for the pipeline."""
    repo_dir = repo_dir or AERON7_DIR
    years = years or [2022, 2023]

    if clone or not repo_dir.exists():
        ensure_repo(repo_dir, years=years)

    return load_aeron7_combined(repo_dir, years=years, output_dir=output_dir)
