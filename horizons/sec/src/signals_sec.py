"""Multi-horizon rules votes + adaptive / ML-aware consensus."""

from __future__ import annotations

from dataclasses import dataclass

from config import HORIZONS_SEC, USE_NIFTY_RELATIVE, USE_ZSCORE_RETURNS
from src.features_sec import HorizonFeature
from src.weights import HorizonWeightTracker, get_weight_tracker


@dataclass
class HorizonVote:
    horizon_sec: int
    vote: str  # BUY / SELL / FLAT
    fut_ret: float | None
    breadth_score: float
    source: str = "rules"  # rules | blend | ml
    ml_proba: float | None = None


def _signal_ret(feat: HorizonFeature) -> float | None:
    if USE_ZSCORE_RETURNS and feat.z_ret is not None:
        return feat.z_ret
    return feat.fut_ret


def _vote_one(feat: HorizonFeature, ret_thresh: float = 0.00005) -> HorizonVote:
    """Signed fut return (or z-score) + breadth must agree for a vote."""
    ret = _signal_ret(feat)
    br = feat.breadth
    if ret is None:
        return HorizonVote(feat.horizon_sec, "FLAT", feat.fut_ret, br.score)

    # z-scores use a unitless threshold
    thr = 0.35 if USE_ZSCORE_RETURNS and feat.z_ret is not None else ret_thresh

    if ret > thr:
        fut_dir = "BUY"
    elif ret < -thr:
        fut_dir = "SELL"
    else:
        fut_dir = "FLAT"

    if fut_dir == "FLAT":
        vote = "FLAT"
    elif fut_dir == "BUY" and br.direction == "SELL":
        vote = "FLAT"
    elif fut_dir == "SELL" and br.direction == "BUY":
        vote = "FLAT"
    elif fut_dir == br.direction:
        vote = fut_dir
    elif br.direction == "FLAT":
        vote = fut_dir if feat.horizon_sec >= 10 else "FLAT"
    else:
        vote = "FLAT"

    # Optional: on entry horizons, BNF vs NIFTY relative must not contradict
    if (
        USE_NIFTY_RELATIVE
        and vote != "FLAT"
        and feat.horizon_sec >= 10
        and feat.relative_ret is not None
    ):
        if vote == "BUY" and feat.relative_ret < -1e-5:
            vote = "FLAT"
        elif vote == "SELL" and feat.relative_ret > 1e-5:
            vote = "FLAT"

    return HorizonVote(feat.horizon_sec, vote, feat.fut_ret, br.score, source="rules")


def vote_all(features: dict[int, HorizonFeature]) -> dict[int, HorizonVote]:
    return {h: _vote_one(features[h]) for h in HORIZONS_SEC if h in features}


def blend_votes(
    rules: dict[int, HorizonVote],
    ml: dict[int, HorizonVote] | None,
    blend: float,
) -> dict[int, HorizonVote]:
    """Per horizon: if ML warm, blend directions; else keep rules."""
    if not ml or blend <= 0:
        return rules
    out: dict[int, HorizonVote] = {}
    for h, rv in rules.items():
        mv = ml.get(h)
        if mv is None or mv.vote == "FLAT" or mv.source == "cold":
            out[h] = rv
            continue
        if rv.vote == mv.vote:
            out[h] = HorizonVote(h, rv.vote, rv.fut_ret, rv.breadth_score, "blend", mv.ml_proba)
        elif rv.vote == "FLAT":
            # soft: take ML only if blend high
            out[h] = mv if blend >= 0.5 else rv
        elif mv.vote == "FLAT":
            out[h] = rv
        else:
            # conflict → FLAT (conservative)
            out[h] = HorizonVote(h, "FLAT", rv.fut_ret, rv.breadth_score, "blend", mv.ml_proba)
    return out


def longer_consensus(
    votes: dict[int, HorizonVote],
    horizons: tuple[int, ...],
    tracker: HorizonWeightTracker | None = None,
) -> str:
    """Weighted majority among entry horizons. Equal until weight warm-up."""
    tracker = tracker or get_weight_tracker()
    w = tracker.weights(horizons)
    score = 0.0
    for h in horizons:
        v = votes.get(h)
        if not v:
            continue
        wh = w.get(h, 0.0)
        if v.vote == "BUY":
            score += wh
        elif v.vote == "SELL":
            score -= wh
    if score > 0.15:
        return "BUY"
    if score < -0.15:
        return "SELL"
    return "FLAT"


def count_direction(votes: dict[int, HorizonVote], horizons: tuple[int, ...], direction: str) -> int:
    return sum(1 for h in horizons if votes.get(h) and votes[h].vote == direction)


def compute_confidence(
    votes: dict[int, HorizonVote],
    direction: str,
    horizons: tuple[int, ...] | None = None,
) -> float:
    """
    52–95% confidence from entry-horizon consensus (+ optional ML probability).
    direction: BUY (CE / up) or SELL (PE / down).
    """
    from config import ENTRY_HORIZONS_SEC

    horizons = horizons or ENTRY_HORIZONS_SEC
    n_total = len(horizons) or 1
    n_agree = count_direction(votes, horizons, direction)
    # 1/3 → ~61%, 2/3 → ~71%, 3/3 → ~80%
    pct = 52.0 + (n_agree / n_total) * 28.0

    ml_probs: list[float] = []
    for h in horizons:
        v = votes.get(h)
        if not v or v.ml_proba is None or v.vote != direction:
            continue
        ml_probs.append(v.ml_proba if direction == "BUY" else 1.0 - v.ml_proba)
    if ml_probs:
        ml_avg = sum(ml_probs) / len(ml_probs) * 100.0
        pct = 0.55 * pct + 0.45 * ml_avg

    v30 = votes.get(30)
    if v30 and v30.vote == direction and v30.fut_ret is not None:
        pct += min(abs(v30.fut_ret) * 4000.0, 8.0)

    return round(min(95.0, max(52.0, pct)), 0)


def plain_prediction_line(
    votes: dict[int, HorizonVote],
    decision_action: str,
    decision_longer: str,
) -> str:
    """Short plain-English line for live_events / watcher."""
    conf_up = compute_confidence(votes, "BUY")
    conf_dn = compute_confidence(votes, "SELL")
    if decision_action == "ENTER_CE":
        return f"Prediction {conf_up:.0f}% Bank Nifty up — buy CE (best affordable strike)"
    if decision_action == "ENTER_PE":
        return f"Prediction {conf_dn:.0f}% Bank Nifty down — buy PE (best affordable strike)"
    if decision_longer == "BUY":
        return f"Prediction {conf_up:.0f}% up / {conf_dn:.0f}% down — watching for CE entry"
    if decision_longer == "SELL":
        return f"Prediction {conf_dn:.0f}% down / {conf_up:.0f}% up — watching for PE entry"
    return f"Prediction {conf_up:.0f}% up / {conf_dn:.0f}% down — no clear edge, waiting"
