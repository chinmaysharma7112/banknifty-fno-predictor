"""Lightweight two-sided CUSUM on z-returns (optional entry gate)."""

from __future__ import annotations

from dataclasses import dataclass

from config import CUSUM_DRIFT, CUSUM_THRESHOLD


@dataclass
class CusumDetector:
    """Page-style CUSUM; fires when |S| exceeds threshold after drift discount."""

    threshold: float = CUSUM_THRESHOLD
    drift: float = CUSUM_DRIFT
    s_pos: float = 0.0
    s_neg: float = 0.0
    last_side: str = "FLAT"  # BUY / SELL / FLAT
    fired: bool = False

    def update(self, z: float | None) -> str:
        if z is None:
            return self.last_side
        self.s_pos = max(0.0, self.s_pos + z - self.drift)
        self.s_neg = max(0.0, self.s_neg - z - self.drift)
        self.fired = False
        if self.s_pos > self.threshold:
            self.last_side = "BUY"
            self.fired = True
            self.s_pos = 0.0
        elif self.s_neg > self.threshold:
            self.last_side = "SELL"
            self.fired = True
            self.s_neg = 0.0
        return self.last_side

    def allows(self, direction: str) -> bool:
        """When gate is on: allow entry only if last CUSUM side matches (or just fired)."""
        if direction == "FLAT":
            return False
        return self.last_side == direction
