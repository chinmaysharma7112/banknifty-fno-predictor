"""Parquet tick / snapshot recorder by date (buffer in WS; flush on main loop)."""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from config import RECORD_DIR

IST = ZoneInfo("Asia/Kolkata")


class ParquetRecorder:
    """Append tick/snapshot rows in memory; flush only when asked (main thread)."""

    def __init__(self, root: Path | None = None, flush_every: int = 120) -> None:
        self.root = Path(root or RECORD_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.flush_every = flush_every
        self._rows: list[dict] = []
        self._chain_rows: list[dict] = []
        self._lock = threading.Lock()
        self._count = 0

    def record(self, row: dict) -> None:
        with self._lock:
            self._rows.append(row)
            self._count += 1

    def needs_flush(self) -> bool:
        with self._lock:
            return self._count >= self.flush_every

    def flush(self) -> None:
        with self._lock:
            self._flush_unlocked()
            self._flush_chain_unlocked(force=True)

    def _safe_read(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_parquet(path)
        except Exception:
            bad = path.with_suffix(path.suffix + f".bad_{int(time.time())}")
            try:
                path.rename(bad)
            except Exception:
                try:
                    path.unlink(missing_ok=True)
                except Exception:
                    pass
            return pd.DataFrame()

    def _atomic_write(self, path: Path, df: pd.DataFrame) -> None:
        tmp = path.with_name(f"{path.stem}_{int(time.time() * 1000)}_{threading.get_ident()}.tmp")
        df.to_parquet(tmp, index=False)
        for _ in range(5):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                time.sleep(0.05)
        # last resort: keep unique part file
        part = path.with_name(f"{path.stem}_part_{int(time.time() * 1000)}.parquet")
        try:
            tmp.replace(part)
        except Exception:
            tmp.unlink(missing_ok=True)

    def _flush_unlocked(self) -> None:
        if not self._rows:
            return
        df = pd.DataFrame(self._rows)
        self._rows = []
        self._count = 0
        day = datetime.now(IST).strftime("%Y-%m-%d")
        path = self.root / f"ticks_{day}.parquet"
        old = self._safe_read(path)
        if not old.empty:
            df = pd.concat([old, df], ignore_index=True)
        self._atomic_write(path, df)

    def record_tick(
        self,
        symbol: str,
        price: float,
        ts: float | None = None,
        kind: str = "tick",
        extra: dict | None = None,
    ) -> None:
        row = {
            "ts": ts or datetime.now(IST).timestamp(),
            "symbol": symbol,
            "price": price,
            "kind": kind,
        }
        if extra:
            row.update(extra)
        self.record(row)

    def record_chain_snapshot(
        self,
        option_quotes: dict[str, dict],
        option_meta: dict[str, dict],
        spot: float | None = None,
        vix: float | None = None,
        ts: float | None = None,
        *,
        flush_chain_file: bool = False,
    ) -> None:
        ts = ts or datetime.now(IST).timestamp()
        rows: list[dict] = []
        for key, q in option_quotes.items():
            if not (key.startswith("CE_") or key.startswith("PE_")):
                continue
            meta = option_meta.get(key) or {}
            rows.append(
                {
                    "ts": ts,
                    "symbol": key,
                    "tradingsymbol": meta.get("tradingsymbol", ""),
                    "price": float(q.get("ltp") or 0),
                    "bid": float(q.get("bid") or 0),
                    "ask": float(q.get("ask") or 0),
                    "oi": float(q.get("oi") or 0),
                    "strike": meta.get("strike"),
                    "type": meta.get("type"),
                    "offset": meta.get("offset"),
                    "spot": spot,
                    "vix": vix,
                    "kind": "chain_snap",
                }
            )
        if not rows:
            return
        with self._lock:
            self._rows.extend(rows)
            self._count += len(rows)
            self._chain_rows.extend(rows)
            if flush_chain_file or len(self._chain_rows) >= 50:
                self._flush_chain_unlocked(force=True)

    def _flush_chain_unlocked(self, force: bool = False) -> None:
        if not self._chain_rows:
            return
        if not force and len(self._chain_rows) < 50:
            return
        rows = self._chain_rows
        self._chain_rows = []
        day = datetime.now(IST).strftime("%Y-%m-%d")
        path = self.root / f"chain_{day}.parquet"
        df = pd.DataFrame(rows)
        old = self._safe_read(path)
        if not old.empty:
            df = pd.concat([old, df], ignore_index=True)
        self._atomic_write(path, df)
