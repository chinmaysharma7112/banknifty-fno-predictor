"""
López de Prado-style purged CV, embargo, uniqueness weights, light CPCV.

Overlapping 2-bar labels are not IID — purge + embargo + uniqueness weighting
stop train rows whose label windows bleed into the test set.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterator

import numpy as np
import pandas as pd

from config import FORWARD_BARS, WALK_FORWARD


def sample_uniqueness(
    n: int,
    horizon: int | None = None,
) -> np.ndarray:
    """
    Average uniqueness (AFML Ch.4): for each bar t, uniqueness =
    mean over [t, t+h) of 1 / concurrency_at_u.
    Downweights bars whose label windows sit in crowded clusters.

    Concurrency is by **row index**, not elapsed clock time — last bars of one
    session and first bars of the next are treated as adjacent. Fine at 2m OHLC;
    for tick/session-gap data, rederive with time-aware overlap (same spirit as
    bar-duration purge/embargo).
    """
    h = int(horizon if horizon is not None else FORWARD_BARS)
    if n <= 0:
        return np.array([])
    if h <= 0:
        return np.ones(n)

    concurrency = np.zeros(n, dtype=float)
    for t in range(n):
        end = min(t + h, n)
        concurrency[t:end] += 1.0

    uniq = np.zeros(n, dtype=float)
    for t in range(n):
        end = min(t + h, n)
        uniq[t] = float(np.mean(1.0 / concurrency[t:end]))
    # Normalize to mean 1 so loss scale stays similar
    m = uniq.mean()
    if m > 0:
        uniq = uniq / m
    return uniq


def purge_embargo_train_mask(
    index: pd.DatetimeIndex,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    purge_bars: int | None = None,
    embargo_bars: int | None = None,
) -> pd.Series:
    """
    Keep training timestamps that do not overlap the test label window.

    Purge: drop train t where [t, t+purge] overlaps [test_start, test_end]
           (i.e. train labels that reach into the test period).
    Embargo: also drop a buffer of bars immediately after test_end
             (for combinatorial folds that reuse later train data).
    """
    purge = int(
        purge_bars
        if purge_bars is not None
        else WALK_FORWARD.get("purge_bars", FORWARD_BARS)
    )
    embargo = int(
        embargo_bars
        if embargo_bars is not None
        else WALK_FORWARD.get("embargo_bars", FORWARD_BARS)
    )

    # Approximate bar duration from median gap (fallback 1 minute)
    if len(index) >= 2:
        gaps = pd.Series(index).diff().dropna().dt.total_seconds()
        bar_sec = float(gaps.median()) if len(gaps) else 60.0
    else:
        bar_sec = 60.0
    bar_sec = max(bar_sec, 1.0)

    purge_delta = pd.Timedelta(seconds=purge * bar_sec)
    embargo_delta = pd.Timedelta(seconds=embargo * bar_sec)

    # Label for train bar t spans [t, t+purge_delta]; overlaps test if
    # t < test_end and t + purge_delta > test_start  =>  t > test_start - purge
    earliest_overlap = test_start - purge_delta
    # Also exclude anything inside the test window itself
    after_embargo = test_end + embargo_delta

    ts = pd.Series(index, index=index)
    keep = (ts < earliest_overlap) | ((ts > after_embargo))
    # For sequential walk-forward, train is always before test — second clause unused
    # but required for CPCV where train can sit on both sides of a test block.
    keep &= (ts < test_start) | (ts > after_embargo)
    # Stricter: never use rows inside [earliest_overlap, after_embargo]
    keep = (ts < earliest_overlap) | (ts > after_embargo)
    return keep


def apply_purge_to_train(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    purge_bars: int | None = None,
    embargo_bars: int | None = None,
) -> pd.DataFrame:
    """Drop train rows whose forward label window overlaps the test set."""
    if train_df.empty or test_df.empty:
        return train_df
    test_start = test_df.index.min()
    test_end = test_df.index.max()
    # Combine train+test index so bar_sec estimate is stable
    full_idx = train_df.index.append(test_df.index).sort_values().unique()
    mask = purge_embargo_train_mask(
        pd.DatetimeIndex(full_idx),
        test_start,
        test_end,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
    )
    # mask is on full_idx; select train rows
    train_mask = mask.reindex(train_df.index).fillna(False)
    return train_df.loc[train_mask]


def combinatorial_purged_folds(
    index: pd.DatetimeIndex,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_bars: int | None = None,
    embargo_bars: int | None = None,
) -> Iterator[tuple[pd.DatetimeIndex, pd.DatetimeIndex, str]]:
    """
    Light CPCV: split timeline into n_groups contiguous blocks; each combo of
    n_test_groups blocks is a test set; remaining + purge/embargo = train.

    Yields (train_index, test_index, fold_label).
    """
    n = len(index)
    if n < n_groups * 50:
        return
    edges = np.linspace(0, n, n_groups + 1, dtype=int)
    groups = [index[edges[i] : edges[i + 1]] for i in range(n_groups)]
    purge = int(purge_bars if purge_bars is not None else WALK_FORWARD.get("purge_bars", FORWARD_BARS))
    embargo = int(
        embargo_bars
        if embargo_bars is not None
        else WALK_FORWARD.get("embargo_bars", FORWARD_BARS)
    )

    for combo in combinations(range(n_groups), n_test_groups):
        test_idx = groups[combo[0]]
        for g in combo[1:]:
            test_idx = test_idx.append(groups[g])
        test_idx = test_idx.sort_values()
        # Train = all other groups, then purge/embargo vs each contiguous test span
        train_parts = [groups[i] for i in range(n_groups) if i not in combo]
        if not train_parts:
            continue
        train_idx = train_parts[0]
        for p in train_parts[1:]:
            train_idx = train_idx.append(p)
        train_idx = train_idx.sort_values()

        # Purge against the min/max of the (possibly non-contiguous) test set
        # More correctly: purge against each test group separately
        keep = pd.Series(True, index=train_idx)
        for g in combo:
            g_idx = groups[g]
            m = purge_embargo_train_mask(
                pd.DatetimeIndex(train_idx.append(g_idx).sort_values().unique()),
                g_idx.min(),
                g_idx.max(),
                purge_bars=purge,
                embargo_bars=embargo,
            )
            keep &= m.reindex(train_idx).fillna(False)
        train_clean = train_idx[keep.reindex(train_idx).fillna(False).to_numpy()]
        if len(train_clean) < 500 or len(test_idx) < 50:
            continue
        label = "test_" + "_".join(str(c) for c in combo)
        yield train_clean, test_idx, label


def importance_stability(
    importance_frames: list[pd.Series],
    min_folds: int = 2,
) -> pd.DataFrame:
    """
    Across folds: mean importance, std, CV. High CV => unstable / likely noise.
    """
    if len(importance_frames) < min_folds:
        return pd.DataFrame()
    mat = pd.concat(importance_frames, axis=1).fillna(0.0)
    out = pd.DataFrame(
        {
            "mean": mat.mean(axis=1),
            "std": mat.std(axis=1),
        }
    )
    out["cv"] = out["std"] / out["mean"].replace(0, np.nan)
    out = out.sort_values("mean", ascending=False)
    return out
