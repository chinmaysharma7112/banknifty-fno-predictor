"""Loop latency watchdog; optional Numba enable hint."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from config import LATENCY_WARN_MS, NUMBA_AUTO_ENABLE_STREAK, USE_NUMBA


@dataclass
class LatencyWatchdog:
    warn_ms: float = LATENCY_WARN_MS
    auto_streak: int = NUMBA_AUTO_ENABLE_STREAK
    last_ms: float = 0.0
    max_ms: float = 0.0
    slow_streak: int = 0
    warn_count: int = 0
    suggest_numba: bool = False
    _t0: float | None = field(default=None, repr=False)

    def start(self) -> None:
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        if self._t0 is None:
            return 0.0
        ms = (time.perf_counter() - self._t0) * 1000.0
        self._t0 = None
        self.last_ms = ms
        self.max_ms = max(self.max_ms, ms)
        if ms >= self.warn_ms:
            self.slow_streak += 1
            self.warn_count += 1
            if self.slow_streak >= self.auto_streak and not USE_NUMBA:
                self.suggest_numba = True
        else:
            self.slow_streak = 0
        return ms

    def status_line(self) -> str:
        flag = " SLOW" if self.last_ms >= self.warn_ms else ""
        nb = " numba?" if self.suggest_numba else ""
        return f"lat={self.last_ms:.0f}ms{flag}{nb}"
