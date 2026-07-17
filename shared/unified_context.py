"""
Fuse live 1s ticks (sec) with 1-minute history (min/kite) + 14-bank panel.

Used to block CE/PE entries when banks + BNF history disagree with the scalp direction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KITE_1M_CANDIDATES = (
    PROJECT_ROOT / "data" / "kite" / "live_1min.csv",
    PROJECT_ROOT / "data" / "kite" / "train_1min.csv",
    PROJECT_ROOT / "data" / "kite" / "history_3y_1min.csv",
)

# sec NSE tickers -> min CSV symbol suffix
BANK_MAP: dict[str, str] = {
    "HDFCBANK": "HDFCBANK_FUT",
    "ICICIBANK": "ICICIBANK_FUT",
    "SBIN": "SBIN_FUT",
    "KOTAKBANK": "KOTAKBANK_FUT",
    "AXISBANK": "AXISBANK_FUT",
    "BANKBARODA": "BANKBARODA_FUT",
    "PNB": "PNB_FUT",
    "CANBK": "CANBK_FUT",
    "UNIONBANK": "UNIONBANK_FUT",
    "FEDERALBNK": "FEDERALBNK_FUT",
    "INDUSINDBK": "INDUSINDBK_FUT",
    "AUBANK": "AUBANK_FUT",
    "IDFCFIRSTB": "IDFCFIRSTB_FUT",
    "YESBANK": "YESBANK_FUT",
}


@dataclass
class UnifiedSnapshot:
    bnf_ret_5m: float | None
    bnf_ret_15m: float | None
    bank_agree_up: int
    bank_agree_down: int
    bank_total: int
    hist_source: str
    live_breadth_30s: float | None
    aligned_up: bool
    aligned_down: bool
    note: str

    def allows(self, direction: str) -> tuple[bool, str]:
        """direction: BUY (CE) or SELL (PE)."""
        if self.hist_source == "none":
            return False, "no_history"
        if direction == "BUY":
            if self.aligned_up:
                return True, "unified_up"
            return False, f"hist_live_not_up ({self.note})"
        if direction == "SELL":
            if self.aligned_down:
                return True, "unified_down"
            return False, f"hist_live_not_down ({self.note})"
        return False, "bad_dir"


class UnifiedContext:
    """1m history panel + optional live breadth for entry gates."""

    def __init__(self, refresh_sec: float = 60.0) -> None:
        self.refresh_sec = refresh_sec
        self._panel: pd.DataFrame | None = None
        self._last_load: float = 0.0
        self._source = "none"

    def _load_csv_tail(self, minutes: int = 120) -> pd.DataFrame | None:
        path = next((p for p in KITE_1M_CANDIDATES if p.exists()), None)
        if path is None:
            return None
        try:
            df = pd.read_csv(path, parse_dates=["timestamp"])
            df = df.sort_values("timestamp")
            cut = df["timestamp"].max() - pd.Timedelta(minutes=minutes)
            return df.loc[df["timestamp"] >= cut].copy()
        except Exception:
            return None

    def _load_kite_1m(self, kite, minutes: int = 45) -> pd.DataFrame | None:
        try:
            end = datetime.now()
            start = end - timedelta(minutes=minutes)
            rows: list[pd.DataFrame] = []

            # Prefer sec stack helpers when paper sim runs from horizons/sec
            try:
                from src.kite_client import find_banknifty_fut_token, resolve_bank_tokens

                _, fut_tok = find_banknifty_fut_token(kite)
                bank_tokens = resolve_bank_tokens(kite)
            except Exception:
                import sys
                from pathlib import Path

                root = Path(__file__).resolve().parents[1]
                if str(root) not in sys.path:
                    sys.path.insert(0, str(root))
                from src.kite_client import find_banknifty_fut_token

                _, fut_tok = find_banknifty_fut_token(kite)
                nse = {i["tradingsymbol"]: int(i["instrument_token"]) for i in kite.instruments("NSE")}
                bank_tokens = {sym: nse[sym] for sym in BANK_MAP if sym in nse}

            candles = kite.historical_data(fut_tok, start, end, interval="minute")
            if candles:
                part = pd.DataFrame(candles)
                part["timestamp"] = pd.to_datetime(part["date"])
                part["symbol"] = "BANKNIFTY_FUT"
                part["close"] = part["close"].astype(float)
                rows.append(part[["timestamp", "symbol", "close"]])

            for nse_sym, pipe in BANK_MAP.items():
                tok = bank_tokens.get(nse_sym)
                if not tok:
                    continue
                try:
                    c = kite.historical_data(tok, start, end, interval="minute")
                    if not c:
                        continue
                    part = pd.DataFrame(c)
                    part["timestamp"] = pd.to_datetime(part["date"])
                    part["symbol"] = pipe
                    part["close"] = part["close"].astype(float)
                    rows.append(part[["timestamp", "symbol", "close"]])
                except Exception:
                    continue
            if not rows:
                return None
            return pd.concat(rows, ignore_index=True)
        except Exception:
            return None

    def refresh(self, kite=None, force: bool = False) -> None:
        now = time.time()
        if not force and self._panel is not None and (now - self._last_load) < self.refresh_sec:
            return
        panel = None
        source = "none"
        if kite is not None:
            panel = self._load_kite_1m(kite)
            if panel is not None and not panel.empty:
                source = "kite_1m"
        if panel is None or panel.empty:
            panel = self._load_csv_tail()
            source = "csv_1m" if panel is not None and not panel.empty else "none"
        self._panel = panel
        self._source = source
        self._last_load = now

    def _bnf_returns(self) -> tuple[float | None, float | None]:
        if self._panel is None or self._panel.empty:
            return None, None
        bnf = self._panel.loc[self._panel["symbol"] == "BANKNIFTY_FUT"].sort_values("timestamp")
        if len(bnf) < 6:
            return None, None
        c = bnf["close"].astype(float)
        r5 = float(c.iloc[-1] / c.iloc[-6] - 1.0) if len(c) >= 6 else None
        r15 = float(c.iloc[-1] / c.iloc[-16] - 1.0) if len(c) >= 16 else None
        return r5, r15

    def _bank_agreement(self) -> tuple[int, int, int]:
        if self._panel is None or self._panel.empty:
            return 0, 0, 0
        up = down = total = 0
        for nse_sym, pipe in BANK_MAP.items():
            sub = self._panel.loc[self._panel["symbol"] == pipe].sort_values("timestamp")
            if len(sub) < 6:
                continue
            c = sub["close"].astype(float)
            ret = float(c.iloc[-1] / c.iloc[-6] - 1.0)
            total += 1
            if ret > 0.0002:
                up += 1
            elif ret < -0.0002:
                down += 1
        return up, down, total

    def snapshot(self, live_breadth_30s: float | None = None) -> UnifiedSnapshot:
        r5, r15 = self._bnf_returns()
        up, down, total = self._bank_agreement()
        min_bank = 8  # match min-stack agreement bar

        hist_up = (
            r5 is not None
            and r15 is not None
            and r5 > 0.0001
            and r15 > -0.0005
            and up >= min_bank
        )
        hist_down = (
            r5 is not None
            and r15 is not None
            and r5 < -0.0001
            and r15 < 0.0005
            and down >= min_bank
        )
        live_up = live_breadth_30s is not None and live_breadth_30s > 0.15
        live_down = live_breadth_30s is not None and live_breadth_30s < -0.15

        aligned_up = hist_up and (live_up or live_breadth_30s is None)
        aligned_down = hist_down and (live_down or live_breadth_30s is None)

        parts = [
            f"src={self._source}",
            f"bnf5m={r5:.4f}" if r5 is not None else "bnf5m=?",
            f"bnf15m={r15:.4f}" if r15 is not None else "bnf15m=?",
            f"banks={up}up/{down}dn/{total}",
            f"live_br={live_breadth_30s:+.2f}" if live_breadth_30s is not None else "live_br=?",
        ]
        return UnifiedSnapshot(
            bnf_ret_5m=r5,
            bnf_ret_15m=r15,
            bank_agree_up=up,
            bank_agree_down=down,
            bank_total=total,
            hist_source=self._source,
            live_breadth_30s=live_breadth_30s,
            aligned_up=aligned_up,
            aligned_down=aligned_down,
            note=" ".join(parts),
        )

    def allows(self, direction: str, snap: UnifiedSnapshot) -> tuple[bool, str]:
        return snap.allows(direction)


def allows_direction(snap: UnifiedSnapshot, direction: str) -> tuple[bool, str]:
    return snap.allows(direction)
