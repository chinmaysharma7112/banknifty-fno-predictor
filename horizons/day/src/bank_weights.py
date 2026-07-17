"""Approximate Bank Nifty free-float weights (14 constituents, 2026). Sum ~1.0."""

BANK_NIFTY_WEIGHTS: dict[str, float] = {
    "HDFCBANK_FUT": 0.28,
    "ICICIBANK_FUT": 0.23,
    "SBIN_FUT": 0.10,
    "AXISBANK_FUT": 0.09,
    "KOTAKBANK_FUT": 0.09,
    "BANKBARODA_FUT": 0.035,
    "UNIONBANK_FUT": 0.030,
    "PNB_FUT": 0.028,
    "CANBK_FUT": 0.025,
    "FEDERALBNK_FUT": 0.022,
    "INDUSINDBK_FUT": 0.020,
    "AUBANK_FUT": 0.018,
    "IDFCFIRSTB_FUT": 0.017,
    "YESBANK_FUT": 0.015,
    # extras outside index
    "BANDHANBNK_FUT": 0.005,
    "MAHABANK_FUT": 0.005,
    "RBLBANK_FUT": 0.005,
    "BANKINDIA_FUT": 0.005,
    "INDIANB_FUT": 0.005,
}


def normalize_weights(symbols: list[str]) -> dict[str, float]:
    """Renormalize known weights over symbols present."""
    raw = {s: BANK_NIFTY_WEIGHTS.get(s, 0.01) for s in symbols}
    total = sum(raw.values()) or 1.0
    return {s: w / total for s, w in raw.items()}
