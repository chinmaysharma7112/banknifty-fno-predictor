"""Adaptive EWMA horizon weights from directional hit-rate."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import (
    ADAPTIVE_WEIGHTS,
    ENTRY_HORIZONS_SEC,
    HORIZONS_SEC,
    WEIGHT_EWMA_ALPHA,
    WEIGHT_FLOOR,
    WEIGHT_WARMUP_SAMPLES,
)


@dataclass
class HorizonWeightTracker:
    """
    Tracks whether each horizon's directional vote matched subsequent fut return.
    Until warm-up, weights stay equal. Then EWMA hit-rate → normalized weights.
    """

    alpha: float = WEIGHT_EWMA_ALPHA
    warmup: int = WEIGHT_WARMUP_SAMPLES
    floor: float = WEIGHT_FLOOR
    hit_ewma: dict[int, float] = field(default_factory=dict)
    samples: dict[int, int] = field(default_factory=dict)
    # pending: list of (resolve_ts, horizon, vote_sign) vote_sign +1 BUY / -1 SELL
    _pending: list[tuple[float, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for h in HORIZONS_SEC:
            self.hit_ewma.setdefault(h, 0.5)
            self.samples.setdefault(h, 0)

    def observe_vote(self, horizon: int, vote: str, now_ts: float) -> None:
        if vote == "BUY":
            sign = 1
        elif vote == "SELL":
            sign = -1
        else:
            return
        self._pending.append((now_ts + float(horizon), horizon, sign))

    def resolve(self, now_ts: float, fut_ret_by_horizon: dict[int, float | None]) -> None:
        keep: list[tuple[float, int, int]] = []
        for resolve_ts, h, sign in self._pending:
            if now_ts < resolve_ts:
                keep.append((resolve_ts, h, sign))
                continue
            ret = fut_ret_by_horizon.get(h)
            if ret is None:
                keep.append((resolve_ts, h, sign))
                continue
            hit = 1.0 if (ret > 0 and sign > 0) or (ret < 0 and sign < 0) else 0.0
            prev = self.hit_ewma.get(h, 0.5)
            self.hit_ewma[h] = self.alpha * hit + (1.0 - self.alpha) * prev
            self.samples[h] = self.samples.get(h, 0) + 1
        self._pending = keep[-500:]  # bound memory

    def weights(self, horizons: tuple[int, ...] | None = None) -> dict[int, float]:
        horizons = horizons or ENTRY_HORIZONS_SEC
        if not ADAPTIVE_WEIGHTS:
            eq = 1.0 / max(len(horizons), 1)
            return {h: eq for h in horizons}

        ready = all(self.samples.get(h, 0) >= self.warmup for h in horizons)
        if not ready:
            eq = 1.0 / max(len(horizons), 1)
            return {h: eq for h in horizons}

        raw = {h: max(self.floor, self.hit_ewma.get(h, 0.5)) for h in horizons}
        s = sum(raw.values()) or 1.0
        return {h: v / s for h, v in raw.items()}

    def summary(self, horizons: tuple[int, ...] | None = None) -> str:
        horizons = horizons or ENTRY_HORIZONS_SEC
        w = self.weights(horizons)
        parts = [f"{h}s={w[h]:.2f}(n={self.samples.get(h, 0)})" for h in horizons]
        return " ".join(parts)


_tracker: HorizonWeightTracker | None = None


def get_weight_tracker() -> HorizonWeightTracker:
    global _tracker
    if _tracker is None:
        _tracker = HorizonWeightTracker()
    return _tracker
