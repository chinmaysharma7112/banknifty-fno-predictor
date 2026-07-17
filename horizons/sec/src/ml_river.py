"""Phase 2: River online models per horizon (same policy shell)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

from config import (
    HORIZONS_SEC,
    MODEL_DIR,
    RIVER_BLEND,
    RIVER_FLAT_PROBA_BAND,
    RIVER_MODEL_PATH,
    RIVER_WARMUP_SAMPLES,
)
from src.features_sec import HorizonFeature
from src.signals_sec import HorizonVote

try:
    from river import compose, linear_model, optim, preprocessing

    _RIVER_OK = True
except Exception:  # noqa: BLE001
    _RIVER_OK = False


def river_available() -> bool:
    return _RIVER_OK


def _new_model():
    return compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(optimizer=optim.SGD(0.05)),
    )


def feat_to_x(feat: HorizonFeature) -> dict[str, float]:
    return {
        "fut_ret": float(feat.fut_ret or 0.0),
        "z_ret": float(feat.z_ret if feat.z_ret is not None else feat.fut_ret or 0.0),
        "breadth": float(feat.breadth.score),
        "ewma": float(feat.ewma_px or 0.0),
        "horizon": float(feat.horizon_sec),
        "nifty_ret": float(feat.nifty_ret or 0.0),
        "relative_ret": float(feat.relative_ret or 0.0),
    }


@dataclass
class HorizonRiverBank:
    """One online classifier per horizon; labels = forward up (True) / down (False)."""

    warmup: int = RIVER_WARMUP_SAMPLES
    flat_band: float = RIVER_FLAT_PROBA_BAND
    models: dict[int, object] = field(default_factory=dict)
    n_learn: dict[int, int] = field(default_factory=dict)
    # pending labels: (resolve_ts, horizon, x)
    _pending: list[tuple[float, int, dict[str, float]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not _RIVER_OK:
            return
        for h in HORIZONS_SEC:
            self.models.setdefault(h, _new_model())
            self.n_learn.setdefault(h, 0)

    def is_warm(self, horizon: int) -> bool:
        return self.n_learn.get(horizon, 0) >= self.warmup

    def predict_votes(self, features: dict[int, HorizonFeature]) -> dict[int, HorizonVote]:
        out: dict[int, HorizonVote] = {}
        if not _RIVER_OK:
            return out
        for h, feat in features.items():
            model = self.models.get(h)
            if model is None:
                continue
            x = feat_to_x(feat)
            if not self.is_warm(h):
                out[h] = HorizonVote(h, "FLAT", feat.fut_ret, feat.breadth.score, "cold", None)
                continue
            try:
                proba = model.predict_proba_one(x)
                p_up = float(proba.get(True, proba.get(1, 0.5)))
            except Exception:  # noqa: BLE001
                out[h] = HorizonVote(h, "FLAT", feat.fut_ret, feat.breadth.score, "cold", None)
                continue
            if abs(p_up - 0.5) < self.flat_band:
                vote = "FLAT"
            elif p_up > 0.5:
                vote = "BUY"
            else:
                vote = "SELL"
            out[h] = HorizonVote(h, vote, feat.fut_ret, feat.breadth.score, "ml", p_up)
        return out

    def queue_example(self, features: dict[int, HorizonFeature], now_ts: float) -> None:
        if not _RIVER_OK:
            return
        for h, feat in features.items():
            if feat.fut_ret is None:
                continue
            self._pending.append((now_ts + float(h), h, feat_to_x(feat)))

    def resolve(self, now_ts: float, fut_ret_by_horizon: dict[int, float | None]) -> None:
        if not _RIVER_OK:
            return
        keep: list[tuple[float, int, dict[str, float]]] = []
        for resolve_ts, h, x in self._pending:
            if now_ts < resolve_ts:
                keep.append((resolve_ts, h, x))
                continue
            ret = fut_ret_by_horizon.get(h)
            if ret is None or ret == 0:
                keep.append((resolve_ts, h, x))
                continue
            y = bool(ret > 0)
            try:
                self.models[h].learn_one(x, y)
                self.n_learn[h] = self.n_learn.get(h, 0) + 1
            except Exception:  # noqa: BLE001
                pass
        self._pending = keep[-2000:]

    def learn_immediate(self, horizon: int, x: dict[str, float], y: bool) -> None:
        if not _RIVER_OK or horizon not in self.models:
            return
        self.models[horizon].learn_one(x, y)
        self.n_learn[horizon] = self.n_learn.get(horizon, 0) + 1

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or RIVER_MODEL_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"models": self.models, "n_learn": self.n_learn}, f)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> HorizonRiverBank:
        path = Path(path or RIVER_MODEL_PATH)
        bank = cls()
        if not path.exists():
            return bank
        with path.open("rb") as f:
            data = pickle.load(f)
        bank.models = data.get("models", bank.models)
        bank.n_learn = data.get("n_learn", bank.n_learn)
        return bank

    def summary(self) -> str:
        parts = [f"{h}s=n{self.n_learn.get(h, 0)}" for h in HORIZONS_SEC]
        return " ".join(parts)


def maybe_load_bank(enabled: bool) -> HorizonRiverBank | None:
    if not enabled:
        return None
    if not _RIVER_OK:
        print("WARNING: river not installed; ML disabled. pip install river")
        return None
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if RIVER_MODEL_PATH.exists():
        return HorizonRiverBank.load()
    return HorizonRiverBank()
