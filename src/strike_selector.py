"""Pick the best CE/PE strike from the live option chain for a given signal."""

from __future__ import annotations

import math
from dataclasses import dataclass

from config import OPTION_MODEL, STRIKE_SELECT, TRADING
from src.kite_options import (
    _load_bnf_options,
    _moneyness,
    atm_strike,
    nearest_expiry_options,
    quote_atm_pair,
)
from src.kite_client import find_banknifty_fut_token, get_kite, kite_configured


@dataclass
class StrikePick:
    tradingsymbol: str
    strike: float
    option_type: str
    expiry: str
    ltp: float
    oi: float
    cost_inr: float
    moneyness: str
    score: float
    reason: str


def _strike_list(spot: float, each_side: int, step: int) -> list[float]:
    atm = atm_strike(spot, step)
    return [atm + i * step for i in range(-each_side, each_side + 1)]


def _chain_rows(
    kite,
    expiry,
    opt_type: str,
    strikes: list[float],
) -> list[dict]:
    opts = _load_bnf_options(kite)
    strike_set = {float(s) for s in strikes}
    rows = [
        i
        for i in opts
        if i["expiry"] == expiry
        and i["instrument_type"] == opt_type
        and float(i["strike"]) in strike_set
    ]
    return rows


def _batch_quote(kite, rows: list[dict]) -> dict[str, dict]:
    """Kite quote for OI + LTP (chunks of 200)."""
    out: dict[str, dict] = {}
    keys = [f"NFO:{r['tradingsymbol']}" for r in rows]
    for i in range(0, len(keys), 200):
        chunk = keys[i : i + 200]
        try:
            part = kite.quote(chunk)
            out.update(part)
        except Exception:
            continue
    return out


def _moneyness_score(spot: float, strike: float, opt_type: str, confidence: float) -> float:
    """
    ATM best for high confidence; slight OTM ok for lottery with moderate conf.
    CE: higher strike = more OTM. PE: lower strike = more OTM.
    """
    atm = atm_strike(spot, OPTION_MODEL["strike_step"])
    steps_from_atm = abs(strike - atm) / OPTION_MODEL["strike_step"]

    if opt_type == "CE":
        otm_steps = max(0, (strike - atm) / OPTION_MODEL["strike_step"])
        itm_steps = max(0, (atm - strike) / OPTION_MODEL["strike_step"])
    else:
        otm_steps = max(0, (atm - strike) / OPTION_MODEL["strike_step"])
        itm_steps = max(0, (strike - atm) / OPTION_MODEL["strike_step"])

    # ATM peak
    base = 1.0 - 0.12 * steps_from_atm

    # Slight OTM boost when confidence high (more % gain potential)
    if otm_steps == 1 and confidence >= 0.75:
        base += 0.08
    # Deep OTM penalized (needs huge move)
    if otm_steps >= 3:
        base -= 0.25 * (otm_steps - 2)
    # Deep ITM penalized (expensive, low % return on small capital)
    if itm_steps >= 2:
        base -= 0.15 * (itm_steps - 1)

    return max(0.1, base)


def _oi_score(oi: float, all_oi: list[float]) -> float:
    if oi <= 0 or not all_oi:
        return 0.0
    mx = max(all_oi) or 1.0
    return min(1.0, math.log1p(oi) / math.log1p(mx))


def score_candidate(
    spot: float,
    row: dict,
    quote: dict,
    opt_type: str,
    confidence: float,
    balance_inr: float,
    all_oi: list[float],
    min_premium: float | None = None,
    min_oi: float | None = None,
) -> StrikePick | None:
    sym = row["tradingsymbol"]
    key = f"NFO:{sym}"
    if key not in quote:
        return None

    q = quote[key]
    ltp = float(q.get("last_price") or 0)
    oi = float(q.get("oi") or 0)
    strike = float(row["strike"])
    lot = int(row.get("lot_size") or TRADING["lot_size"])
    cost = ltp * lot

    min_p = STRIKE_SELECT["min_premium"] if min_premium is None else min_premium
    min_o = STRIKE_SELECT["min_oi"] if min_oi is None else min_oi
    if ltp < min_p or ltp > STRIKE_SELECT["max_premium"]:
        return None
    if oi < min_o:
        return None

    money = _moneyness(spot, strike, opt_type)
    m_score = _moneyness_score(spot, strike, opt_type, confidence)
    oi_sc = _oi_score(oi, all_oi)
    afford = 1.0 if cost <= balance_inr else 0.0
    conf_sc = confidence

    total = (
        STRIKE_SELECT["prefer_atm_weight"] * m_score
        + STRIKE_SELECT["prefer_oi_weight"] * oi_sc
        + STRIKE_SELECT["prefer_confidence_weight"] * conf_sc
        + STRIKE_SELECT["prefer_affordable_weight"] * afford
    )

    if afford <= 0:
        total *= 0.15  # still rank but heavily penalize unaffordable

    reason = f"{money} strike {strike:.0f}, OI {oi:,.0f}, Rs {cost:,.0f}/lot"
    return StrikePick(
        tradingsymbol=sym,
        strike=strike,
        option_type=opt_type,
        expiry=str(row["expiry"]),
        ltp=ltp,
        oi=oi,
        cost_inr=cost,
        moneyness=money,
        score=total,
        reason=reason,
    )


def pick_best_strike(
    pred_up: int,
    confidence: float,
    spot: float | None = None,
    balance_inr: float | None = None,
    require_affordable: bool = False,
    strikes_each_side: int | None = None,
) -> dict:
    """
    Scan ATM ± N strikes on nearest expiry; return best CE (BUY) or PE (SELL).
    Low balances expand the OTM scan so cheap contracts can be found.
    """
    if not STRIKE_SELECT.get("enabled", True) or not kite_configured():
        return {}

    balance = balance_inr if balance_inr is not None else STRIKE_SELECT["balance_inr"]
    opt_type = "CE" if pred_up == 1 else "PE"
    lot = int(TRADING["lot_size"])
    max_prem = balance / max(lot, 1)

    kite = get_kite()
    if spot is None:
        fut_sym, _ = find_banknifty_fut_token(kite)
        spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])

    each_side = strikes_each_side if strikes_each_side is not None else STRIKE_SELECT["strikes_each_side"]
    # Small capital → scan farther OTM for cheap premiums
    if max_prem < 80:
        each_side = max(each_side, 30)
    elif max_prem < 200:
        each_side = max(each_side, 18)
    elif max_prem < 500:
        each_side = max(each_side, 12)
    elif max_prem < 700:
        each_side = max(each_side, 25)  # Rs ~10k books: ATM often unaffordable

    def _scan(each: int) -> list[StrikePick]:
        strike_list = _strike_list(spot, each, OPTION_MODEL["strike_step"])
        chain = _chain_rows(kite, expiry, opt_type, strike_list)
        if not chain:
            return []
        q = _batch_quote(kite, chain)
        oi = [
            float(q.get(f"NFO:{r['tradingsymbol']}", {}).get("oi") or 0)
            for r in chain
        ]
        out: list[StrikePick] = []
        for row in chain:
            pick = score_candidate(spot, row, q, opt_type, confidence, balance, oi)
            if pick:
                out.append(pick)
        out.sort(key=lambda p: p.score, reverse=True)
        return out

    expiry = nearest_expiry_options(kite)
    picks = _scan(each_side)
    if not picks and each_side < 40:
        picks = _scan(40)
    elif picks and not any(p.cost_inr <= balance for p in picks) and each_side < 40:
        wide = _scan(40)
        if wide:
            picks = wide

    if not picks:
        if require_affordable:
            return {"has_option_data": False, "skip_reason": "empty_chain"}
        return _fallback_atm(spot, pred_up)

    affordable = [p for p in picks if p.cost_inr <= balance]
    if require_affordable:
        if not affordable:
            return {
                "has_option_data": False,
                "skip_reason": f"none_affordable_under_Rs{balance:.0f}",
                "cheapest_cost": min(p.cost_inr for p in picks),
                "scanned_strikes": len(picks),
            }
        best = affordable[0]
    else:
        best = picks[0]
        if affordable and best.cost_inr > balance:
            best = affordable[0]

    atm_meta = quote_atm_pair(kite, spot=spot)
    alts = [p for p in picks if p.tradingsymbol != best.tradingsymbol][:3]

    return {
        "has_option_data": True,
        "strike": best.strike,
        "expiry": best.expiry,
        "recommended_option": best.tradingsymbol,
        "option_cost_inr": best.cost_inr,
        "option_ltp": best.ltp,
        "option_oi": best.oi,
        "strike_pick_reason": f"score {best.score:.2f} — {best.reason}",
        "alternate_strikes": ", ".join(
            f"{p.tradingsymbol}({p.score:.2f})" for p in alts
        ),
        "ce_symbol": atm_meta.get("ce_symbol", ""),
        "pe_symbol": atm_meta.get("pe_symbol", ""),
        "ce_ltp": atm_meta.get("ce_ltp") or 0,
        "pe_ltp": atm_meta.get("pe_ltp") or 0,
        "scanned_strikes": len(picks),
        "option_type": opt_type,
        "affordable": best.cost_inr <= balance,
    }


def _fallback_atm(spot: float, pred_up: int) -> dict:
    kite = get_kite()
    meta = quote_atm_pair(kite, spot=spot)
    if not meta:
        return {"has_option_data": False}
    meta["has_option_data"] = True
    meta["strike_pick_reason"] = "ATM fallback (chain scan empty)"
    if pred_up == 1:
        meta["recommended_option"] = meta.get("ce_symbol", "")
        meta["option_cost_inr"] = meta.get("ce_cost") or 0
        meta["option_ltp"] = meta.get("ce_ltp") or 0
    else:
        meta["recommended_option"] = meta.get("pe_symbol", "")
        meta["option_cost_inr"] = meta.get("pe_cost") or 0
        meta["option_ltp"] = meta.get("pe_ltp") or 0
    return meta


def scan_ranked_strikes(
    pred_up: int,
    confidence: float,
    spot: float | None = None,
    strikes_each_side: int = 30,
    min_premium: float | None = None,
    min_oi: float | None = None,
) -> list[StrikePick]:
    """One chain scan; caller filters by balance. Used by multi-capital paper."""
    if not STRIKE_SELECT.get("enabled", True) or not kite_configured():
        return []
    opt_type = "CE" if pred_up == 1 else "PE"
    kite = get_kite()
    if spot is None:
        fut_sym, _ = find_banknifty_fut_token(kite)
        spot = float(kite.ltp([f"NFO:{fut_sym}"])[f"NFO:{fut_sym}"]["last_price"])
    expiry = nearest_expiry_options(kite)
    strikes = _strike_list(spot, strikes_each_side, OPTION_MODEL["strike_step"])
    rows = _chain_rows(kite, expiry, opt_type, strikes)
    if not rows:
        return []
    quotes = _batch_quote(kite, rows)
    oi_vals = [
        float(quotes.get(f"NFO:{r['tradingsymbol']}", {}).get("oi") or 0) for r in rows
    ]
    picks: list[StrikePick] = []
    for row in rows:
        pick = score_candidate(
            spot,
            row,
            quotes,
            opt_type,
            confidence,
            balance_inr=1e9,
            all_oi=oi_vals,
            min_premium=min_premium,
            min_oi=min_oi,
        )
        if pick:
            picks.append(pick)
    picks.sort(key=lambda p: p.score, reverse=True)
    return picks


def pick_from_ranked(
    picks: list[StrikePick],
    balance_inr: float,
) -> StrikePick | None:
    affordable = [p for p in picks if p.cost_inr <= balance_inr]
    return affordable[0] if affordable else None


def format_strike_table(pred_up: int, confidence: float, balance_inr: float = 5000) -> str:
    """Text table of top strikes for CLI."""
    meta = pick_best_strike(pred_up, confidence, balance_inr=balance_inr)
    if not meta.get("has_option_data"):
        return "No option chain data (Kite login required)."

    lines = [
        f"Direction: {'BUY CE' if pred_up == 1 else 'BUY PE'} @ {confidence:.1%} confidence",
        f"Balance filter: Rs {balance_inr:,.0f}/lot max",
        f"Scanned: {meta.get('scanned_strikes', '?')} strikes on {meta.get('expiry', '')}",
        "",
        f"BEST PICK: {meta.get('recommended_option')} @ {meta.get('option_ltp', 0):.2f}",
        f"  Cost: Rs {meta.get('option_cost_inr', 0):,.0f} | {meta.get('strike_pick_reason', '')}",
    ]
    if meta.get("alternate_strikes"):
        lines.append(f"  Runners-up: {meta['alternate_strikes']}")
    return "\n".join(lines)
