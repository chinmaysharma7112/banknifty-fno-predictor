"""Generate synthetic 1-minute FNO data for pipeline testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import ALL_SYMBOLS, SAMPLE_DIR, TARGET_SYMBOL

# Rough index level for Bank Nifty
BASE_PRICE = 45_000.0
BANK_WEIGHTS = {
    "HDFCBANK_FUT": 0.30,
    "ICICIBANK_FUT": 0.25,
    "SBIN_FUT": 0.20,
    "KOTAKBANK_FUT": 0.15,
    "AXISBANK_FUT": 0.10,
}


def _session_timestamps(days: int) -> pd.DatetimeIndex:
    """Generate trading days (Mon-Fri) with 1-min bars 09:15-15:30 IST."""
    start = pd.Timestamp("2024-01-01")
    end = start + pd.Timedelta(days=days)
    business_days = pd.bdate_range(start, end)
    chunks = []
    for day in business_days:
        day_start = day + pd.Timedelta(hours=9, minutes=15)
        day_end = day + pd.Timedelta(hours=15, minutes=30)
        chunks.append(pd.date_range(day_start, day_end, freq="1min"))
    return pd.DatetimeIndex(np.concatenate([c.values for c in chunks]))


def _simulate_symbol(
    timestamps: pd.DatetimeIndex,
    symbol: str,
    base: float,
    volatility: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(timestamps)
    # Mild autocorrelation for realism
    noise = rng.normal(0, volatility, n)
    returns = pd.Series(noise).ewm(alpha=0.3).mean().values
    close = base * np.exp(np.cumsum(returns))

    spread = close * rng.uniform(0.0001, 0.00025, n)
    bid = close - spread / 2
    ask = close + spread / 2
    high = close * (1 + rng.uniform(0, 0.0004, n))
    low = close * (1 - rng.uniform(0, 0.0004, n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = rng.integers(500, 5000, n)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": symbol,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "oi": rng.integers(100_000, 500_000, n),
            "iv": np.nan,
            "bid": bid,
            "ask": ask,
            "spot": np.nan,
        }
    )

    if symbol == TARGET_SYMBOL:
        df["spot"] = close * (1 - rng.normal(0.0002, 0.0001, n))
    elif symbol.endswith("_CE") or symbol.endswith("_PE"):
        df["iv"] = 0.15 + rng.normal(0, 0.005, n).clip(-0.02, 0.02)
        df["oi"] = rng.integers(50_000, 300_000, n)

    return df


def generate_sample_data(days: int = 120, output_dir: Path | None = None) -> Path:
    """Write per-symbol CSV files under data/sample/."""
    output_dir = output_dir or SAMPLE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamps = _session_timestamps(days)

    # Simulate bank stocks first, then compose index future from weighted sum
    bank_frames = {}
    for i, (sym, weight) in enumerate(BANK_WEIGHTS.items()):
        bank_base = BASE_PRICE * weight * 5
        bank_frames[sym] = _simulate_symbol(
            timestamps, sym, bank_base, volatility=0.00015, seed=100 + i
        )

    # Bank Nifty future tracks weighted bank movement
    bank_close = sum(
        bank_frames[s].set_index("timestamp")["close"] * w
        for s, w in BANK_WEIGHTS.items()
    )
    target = _simulate_symbol(
        timestamps, TARGET_SYMBOL, BASE_PRICE, volatility=0.00018, seed=42
    )
    target = target.set_index("timestamp")
    noise = np.random.default_rng(7).normal(0, 0.00005, len(timestamps))
    target["close"] = bank_close.values * (1 + noise)
    target = target.reset_index()

    ce = _simulate_symbol(timestamps, "BANKNIFTY_ATM_CE", 200, 0.001, seed=201)
    pe = _simulate_symbol(timestamps, "BANKNIFTY_ATM_PE", 180, 0.001, seed=202)

    all_frames = [target, *bank_frames.values(), ce, pe]
    for frame in all_frames:
        sym = frame["symbol"].iloc[0]
        out = output_dir / f"{sym}.csv"
        frame.to_csv(out, index=False)

    combined = output_dir / "combined_fno_1min.csv"
    pd.concat(all_frames, ignore_index=True).to_csv(combined, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample FNO 1-min data")
    parser.add_argument("--days", type=int, default=120, help="Trading days to simulate")
    parser.add_argument("--output", type=str, default=str(SAMPLE_DIR), help="Output directory")
    args = parser.parse_args()

    path = generate_sample_data(days=args.days, output_dir=Path(args.output))
    print(f"Sample data written to: {path}")
    print(f"Symbols: {', '.join(ALL_SYMBOLS)}")


if __name__ == "__main__":
    main()
