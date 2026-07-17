#!/usr/bin/env python3
"""Offline warm-up of River horizon models from recorded Parquet ticks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import HORIZONS_SEC, RECORD_DIR, RIVER_MODEL_PATH, TARGET_FUT  # noqa: E402
from src.ml_river import HorizonRiverBank, feat_to_x, river_available  # noqa: E402
from src.features_sec import HorizonFeature  # noqa: E402
from src.breadth import BreadthResult  # noqa: E402


def _load_ticks(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "ts" not in df.columns or "symbol" not in df.columns:
        raise SystemExit(f"bad parquet columns: {df.columns.tolist()}")
    return df.sort_values("ts")


def _synthetic_rows(n: int = 400) -> pd.DataFrame:
    """Generate synthetic BANKNIFTY path for dry train when no Parquet yet."""
    rng = np.random.default_rng(42)
    ts0 = 1_700_000_000.0
    px = 52000.0
    rows = []
    for i in range(n):
        px *= 1.0 + float(rng.normal(0, 0.0003))
        rows.append({"ts": ts0 + i, "symbol": TARGET_FUT, "price": px, "kind": "synth"})
    return pd.DataFrame(rows)


def train_from_fut_series(ts: np.ndarray, px: np.ndarray, bank: HorizonRiverBank) -> int:
    """Walk-forward: at each t, build crude features from past window, label by forward ret."""
    n = len(ts)
    learned = 0
    ewma = float(px[0])
    alpha = 2.0 / 6.0
    for i in range(60, n - max(HORIZONS_SEC) - 1):
        ewma = alpha * float(px[i]) + (1 - alpha) * ewma
        for h in HORIZONS_SEC:
            j0 = i - h
            if j0 < 0:
                continue
            p0 = float(px[j0])
            p1 = float(px[i])
            if p0 <= 0:
                continue
            fut_ret = (p1 / p0) - 1.0
            # forward label
            k = i + h
            if k >= n:
                continue
            fwd = (float(px[k]) / p1) - 1.0
            if abs(fwd) < 1e-8:
                continue
            # crude z: std of last 60 horizon rets
            rets = []
            for t in range(max(h, i - 60), i):
                a, b = float(px[t - h]), float(px[t])
                if a > 0:
                    rets.append((b / a) - 1.0)
            z = fut_ret / (float(np.std(rets)) + 1e-12) if rets else fut_ret
            feat = HorizonFeature(
                horizon_sec=h,
                fut_ret=fut_ret,
                z_ret=z,
                breadth=BreadthResult(score=np.sign(fut_ret) * 0.3, n_up=0, n_down=0, n_flat=0, direction="FLAT"),
                ewma_px=ewma,
            )
            bank.learn_immediate(h, feat_to_x(feat), bool(fwd > 0))
            learned += 1
    return learned


def main() -> int:
    ap = argparse.ArgumentParser(description="Train River models from Parquet or synth")
    ap.add_argument("--parquet", type=str, default="", help="ticks_YYYY-MM-DD.parquet path")
    ap.add_argument("--synth", action="store_true", help="Train on synthetic path")
    ap.add_argument("--out", type=str, default=str(RIVER_MODEL_PATH))
    args = ap.parse_args()

    if not river_available():
        print("Install river: pip install river")
        return 1

    bank = HorizonRiverBank()
    if args.synth or not args.parquet:
        # try latest record file
        paths = sorted(RECORD_DIR.glob("ticks_*.parquet")) if RECORD_DIR.exists() else []
        if args.parquet:
            df = _load_ticks(Path(args.parquet))
        elif paths and not args.synth:
            df = _load_ticks(paths[-1])
            print(f"Using {paths[-1]}")
        else:
            df = _synthetic_rows()
            print("Using synthetic fut path")
    else:
        df = _load_ticks(Path(args.parquet))

    fut = df[df["symbol"] == TARGET_FUT].copy()
    if fut.empty:
        print(f"No {TARGET_FUT} rows; falling back to synth")
        fut = _synthetic_rows()

    ts = fut["ts"].to_numpy(dtype=float)
    px = fut["price"].to_numpy(dtype=float)
    n = train_from_fut_series(ts, px, bank)
    out = bank.save(Path(args.out))
    print(f"learned={n} saved={out} {bank.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
