"""Numpy ring buffers for ~1 Hz second samples (Phase 1b: EWMA + z-score + Numba)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from config import EWMA_PRICE_SPAN, RING_SECONDS, USE_NUMBA
from src.numba_kernels import ewma_fast, numba_available, return_over_fast


@dataclass
class RingBuffer:
    """Fixed-length circular buffer of (ts, price) at ~1 Hz."""

    capacity: int = RING_SECONDS
    _ts: np.ndarray = field(init=False, repr=False)
    _px: np.ndarray = field(init=False, repr=False)
    _ewma: np.ndarray = field(init=False, repr=False)
    _n: int = field(default=0, init=False)
    _i: int = field(default=0, init=False)
    _ewma_state: float | None = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self._ts = np.zeros(self.capacity, dtype=np.float64)
        self._px = np.zeros(self.capacity, dtype=np.float64)
        self._ewma = np.zeros(self.capacity, dtype=np.float64)

    def _use_numba(self) -> bool:
        return bool(USE_NUMBA and numba_available())

    def push(self, ts: float, price: float, ewma_span: int = EWMA_PRICE_SPAN) -> None:
        alpha = 2.0 / (ewma_span + 1.0)
        with self._lock:
            if self._ewma_state is None:
                self._ewma_state = float(price)
            else:
                self._ewma_state = alpha * float(price) + (1.0 - alpha) * self._ewma_state
            self._ts[self._i] = ts
            self._px[self._i] = price
            self._ewma[self._i] = self._ewma_state
            self._i = (self._i + 1) % self.capacity
            self._n = min(self._n + 1, self.capacity)

    def latest(self) -> tuple[float, float] | None:
        with self._lock:
            if self._n == 0:
                return None
            idx = (self._i - 1) % self.capacity
            return float(self._ts[idx]), float(self._px[idx])

    def latest_ewma(self) -> float | None:
        with self._lock:
            return self._ewma_state

    def _chrono(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self._n
        if n < self.capacity:
            return self._ts[:n].copy(), self._px[:n].copy(), self._ewma[:n].copy()
        ts = np.concatenate([self._ts[self._i :], self._ts[: self._i]])
        px = np.concatenate([self._px[self._i :], self._px[: self._i]])
        ew = np.concatenate([self._ewma[self._i :], self._ewma[: self._i]])
        return ts, px, ew

    def return_over(
        self,
        horizon_sec: float,
        now: float | None = None,
        *,
        use_ewma: bool = False,
    ) -> float | None:
        """Price (or EWMA) return over horizon_sec from latest sample."""
        with self._lock:
            if self._n < 2:
                return None
            ts, px, ew = self._chrono()
            series = ew if use_ewma else px
            t_end = float(ts[-1]) if now is None else float(now)
            if self._use_numba():
                return return_over_fast(ts, series, t_end, float(horizon_sec))
            t_start = t_end - horizon_sec
            idxs = np.where(ts <= t_start)[0]
            if len(idxs) == 0:
                return None
            p0 = float(series[idxs[-1]])
            p1 = float(series[-1])
            if p0 <= 0:
                return None
            return (p1 / p0) - 1.0

    def zscore_return(
        self,
        horizon_sec: float,
        lookback_sec: float,
        now: float | None = None,
        *,
        use_ewma: bool = False,
    ) -> float | None:
        """Vol-normalized return: ret / std of overlapping horizon returns in lookback."""
        ret = self.return_over(horizon_sec, now=now, use_ewma=use_ewma)
        if ret is None:
            return None
        with self._lock:
            if self._n < max(10, int(horizon_sec) + 5):
                return None
            ts, px, ew = self._chrono()
            series = ew if use_ewma else px
            t_end = float(ts[-1]) if now is None else float(now)
            t_min = t_end - lookback_sec
            rets: list[float] = []
            # sample every ~1s within lookback
            for i in range(len(ts) - 1, -1, -1):
                if ts[i] < t_min:
                    break
                t_i = float(ts[i])
                t0 = t_i - horizon_sec
                jdx = np.where(ts <= t0)[0]
                if len(jdx) == 0:
                    continue
                p0 = float(series[jdx[-1]])
                p1 = float(series[i])
                if p0 > 0:
                    rets.append((p1 / p0) - 1.0)
            if len(rets) < 5:
                return ret  # not enough history — raw ret as weak z
            std = float(np.std(rets, ddof=1))
            if std < 1e-8:
                return 0.0
            z = ret / std
            # clamp extreme warmup spikes
            return float(max(-5.0, min(5.0, z)))

    def ewma_price(self, span: int = EWMA_PRICE_SPAN) -> float | None:
        with self._lock:
            if self._ewma_state is not None and span == EWMA_PRICE_SPAN:
                return self._ewma_state
            if self._n == 0:
                return None
            _, px, _ = self._chrono()
            if self._use_numba():
                return ewma_fast(px, span)
            alpha = 2.0 / (span + 1.0)
            e = float(px[0])
            for x in px[1:]:
                e = alpha * float(x) + (1.0 - alpha) * e
            return e

    def size(self) -> int:
        with self._lock:
            return self._n


class MarketBuffers:
    """Named ring buffers for BNF fut, banks, and option keys."""

    def __init__(self, capacity: int = RING_SECONDS) -> None:
        self.capacity = capacity
        self.buffers: dict[str, RingBuffer] = {}
        self._lock = threading.Lock()

    def get(self, name: str) -> RingBuffer:
        with self._lock:
            if name not in self.buffers:
                self.buffers[name] = RingBuffer(capacity=self.capacity)
            return self.buffers[name]

    def push(self, name: str, ts: float, price: float) -> None:
        self.get(name).push(ts, price)

    def latest_price(self, name: str) -> float | None:
        pair = self.get(name).latest()
        return pair[1] if pair else None
