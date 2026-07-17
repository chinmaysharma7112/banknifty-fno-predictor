"""Second-horizon Bank Nifty paper system — Phase 1 + 1b + 2 config."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RECORD_DIR = DATA_DIR / "record"
MODEL_DIR = DATA_DIR / "models"
OUTPUT_DIR = ROOT / "output"

# Horizons (seconds)
HORIZONS_SEC: tuple[int, ...] = (2, 5, 10, 20, 30)
# Entry consensus uses these
ENTRY_HORIZONS_SEC: tuple[int, ...] = (10, 20, 30)
# Sticky HOLD / dip: 2s conflict vs 5s+ support (plan: short SELL + 5s+ BUY → HOLD)
STICKY_HORIZONS_SEC: tuple[int, ...] = (5, 10, 20, 30)
SHORT_HORIZON_SEC = 2

# India VIX (best-effort quote, not true 1s) — optional entry gate
VIX_POLL_SEC = 30
VIX_GATE_ENABLED = True
VIX_MAX_FOR_ENTRY = 28.0  # block new entries if quote > this; skipped if no quote
CHAIN_SNAPSHOT_SEC = 10  # ATM±2 bid/ask/OI bundle to Parquet
REST_POLL_SEC = 2.0  # REST quote supplement; WS is primary
FUT_LTP_POLL_SEC = 1.0  # always refresh BNF fut LTP each second (cheap)

# Ring buffer: keep ~15 min of 1 Hz samples (live session context)
RING_SECONDS = 900
RING_SEED_MINUTES = 15  # pre-fill from Kite 1m at stream start (avoids buffer=0 warmup)
LOOP_INTERVAL_SEC = 1.0

# --- Phase 1b ---
EWMA_PRICE_SPAN = 5  # light price denoise
USE_EWMA_RETURNS = True  # returns from EWMA-smoothed price path
USE_ZSCORE_RETURNS = True
ZSCORE_LOOKBACK_SEC = 120
LATENCY_WARN_MS = 200.0  # watchdog: warn / consider Numba above this
USE_NUMBA = False  # set True or auto-enable after repeated slow loops
NUMBA_AUTO_ENABLE_STREAK = 5

# Adaptive EWMA horizon weights (hit-rate). Equal until warm-up.
ADAPTIVE_WEIGHTS = True
WEIGHT_WARMUP_SAMPLES = 30  # per horizon before leaving equal weight
WEIGHT_EWMA_ALPHA = 0.05
WEIGHT_FLOOR = 0.05  # min relative weight after normalize

# --- Phase 2 (River) ---
USE_RIVER_ML = False  # enable via --ml or set True
RIVER_WARMUP_SAMPLES = 50  # per horizon before ML vote blends in
RIVER_BLEND = 0.4  # weight of ML vote vs rules when warm (0=rules only)
RIVER_FLAT_PROBA_BAND = 0.1  # |p-0.5| below this → FLAT
RIVER_MODEL_PATH = MODEL_DIR / "river_horizons.pkl"

# Sticky policy
STOP_LOSS_PCT = 0.10  # 10% premium stop (ATM / higher premium)
STOP_LOSS_PCT_OTM = 0.15  # wider stop for cheap OTM (less noise stop-outs)
OTM_STOP_PREMIUM_THRESH = 130.0  # Rs/unit — below this use STOP_LOSS_PCT_OTM
# Take profit tuned for small-capital scalps (~Rs 1k on Rs 5k deploy ≈ 20%)
TAKE_PROFIT_PCT = 0.20  # 20% premium move target before charge-aware TP
MIN_HOLD_SEC = 60  # no longer_flip until held at least this long
CHARGE_TP_MULT = 1.5  # take profit only if gross >= this × estimated RT charges
COOLDOWN_AFTER_EXIT_SEC = 45  # pause after every exit (not only stops)
MIN_ENTRY_CONSENSUS = 3  # ALL of 10s+20s+30s must agree (was 2 → fewer but higher-quality trades)
MIN_CONFIDENCE_FOR_ENTRY = 75.0  # block entries below this (3/3 ≈ 80%)
REQUIRE_SHORT_ALIGN = True  # 2s vote must not oppose entry direction
MIN_BREADTH_SCORE = 0.20  # weighted bank basket must agree with direction
MAX_CONSECUTIVE_LOSSES = 2  # pause new entries after N losing exits in a row
COOLDOWN_AFTER_LOSS_SEC = 90  # extra pause after any net-losing exit

# Unified min-history + sec-live gate (shared/unified_context.py)
USE_UNIFIED_CONTEXT = True
UNIFIED_REFRESH_SEC = 60.0
UNIFIED_EXIT_ON_FLIP = True  # exit open CE/PE when banks+BNF history flip against us

# Daily targets (paper)
DAILY_PROFIT_TARGET = 5_000.0  # stop new entries after this net day P&L

# Risk gates
STARTING_CAPITAL = 50_000.0
PAPER_MAX_DEPLOY_PER_TRADE = 5_500.0  # ~Rs 5k premium + charges on 1 lot (lot 30)
PAPER_CASH_DEPLOY_FRAC = 0.85
RISK_PER_TRADE_PCT = 0.01
DAILY_LOSS_BREAKER_PCT = 0.03  # halt new entries if daily PnL < -3%
COOLDOWN_AFTER_STOP_SEC = 120
MAX_TRADES_PER_DAY = 200  # paper sim; raise freely (was 20)
MAX_POSITIONS = 1
LOT_SIZE = 15  # BANKNIFTY option lot (verify on Kite)

# Time-of-day (IST, market hours window for entries)
ENTRY_START_HHMM = (9, 20)
ENTRY_END_HHMM = (15, 10)

# Liquidity gate
MAX_SPREAD_PCT = 0.05  # (ask-bid)/mid
MIN_OI = 500
# ATM±15 — deep OTM for Rs 10k (cheap CE/PE ~Rs 150–180/unit × lot 30)
ATM_STRIKE_OFFSETS = tuple(range(-15, 16))
TRADE_STRIKE_OFFSETS = (-2, -1, 0, 1, 2)

# Breadth
BREADTH_RET_THRESHOLD = 0.0001  # min |ret| to count bank as directional

# Bank free-float weights (14 Nifty Bank; refresh periodically). Sum ~1.0
BANK_WEIGHTS: dict[str, float] = {
    "HDFCBANK": 0.28,
    "ICICIBANK": 0.23,
    "SBIN": 0.10,
    "AXISBANK": 0.09,
    "KOTAKBANK": 0.09,
    "BANKBARODA": 0.035,
    "UNIONBANK": 0.030,
    "PNB": 0.028,
    "CANBK": 0.025,
    "FEDERALBNK": 0.022,
    "INDUSINDBK": 0.020,
    "AUBANK": 0.018,
    "IDFCFIRSTB": 0.017,
    "YESBANK": 0.015,
}

BANK_NSE_SYMBOLS: tuple[str, ...] = tuple(BANK_WEIGHTS.keys())

TARGET_FUT = "BANKNIFTY"
STRIKE_STEP = 100

# --- Optional extras (deferred in plan; added only where useful) ---
# NIFTY 50 tick: cheap market context / relative strength for votes + River
SUBSCRIBE_NIFTY50 = True
NIFTY50_NSE = "NIFTY 50"  # Kite NSE tradingsymbol
NIFTY50_BUFFER = "NIFTY50"  # internal ring-buffer key
USE_NIFTY_RELATIVE = True  # soft: contradicting BNF vs NIFTY → FLAT on entry horizons

# CUSUM change-point entry gate (off by default — enable after paper evidence)
CUSUM_GATE_ENABLED = False
CUSUM_THRESHOLD = 4.0  # on cumulative z-return path
CUSUM_DRIFT = 0.25

# DuckDB: optional fast Parquet SQL (pandas fallback if not installed)
# Kalman / ADX: not added (EWMA covers denoise; ADX is noisy at 1s)
