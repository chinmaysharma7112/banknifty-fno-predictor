#!/usr/bin/env python3
"""1s console paper loop for second-horizon Bank Nifty CE/PE (Phase 1/1b/2)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402
from config import (  # noqa: E402
    CHAIN_SNAPSHOT_SEC,
    DAILY_LOSS_BREAKER_PCT,
    ENTRY_HORIZONS_SEC,
    FUT_LTP_POLL_SEC,
    HORIZONS_SEC,
    LOOP_INTERVAL_SEC,
    OUTPUT_DIR,
    REST_POLL_SEC,
    RIVER_BLEND,
    STARTING_CAPITAL,
    TARGET_FUT,
    VIX_POLL_SEC,
)
from src.cusum import CusumDetector  # noqa: E402
from shared.unified_context import UnifiedContext  # noqa: E402
from src.features_sec import compute_horizon_features  # noqa: E402
from src.latency import LatencyWatchdog  # noqa: E402
from src.ml_river import maybe_load_bank  # noqa: E402
from src.numba_kernels import numba_available  # noqa: E402
from src.paper import PaperEngine, _append_event, _ist_clock  # noqa: E402
from src.policy import PolicyDecision, RiskState, decide  # noqa: E402
from src.signals_sec import blend_votes, compute_confidence, plain_prediction_line, vote_all  # noqa: E402
from src.stream import get_state, poll_fut_ltp, poll_rest_snapshot, seed_dry_run, start_stream  # noqa: E402
from src.weights import get_weight_tracker  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")


def _fmt_votes(votes: dict) -> str:
    parts = []
    for h in HORIZONS_SEC:
        v = votes.get(h)
        parts.append(f"{h}s={v.vote if v else '?'}")
    return " ".join(parts)


def _predict_note(decision: PolicyDecision, votes: dict) -> str:
    plain = plain_prediction_line(votes, decision.action, decision.longer)
    return (
        f"{plain} | longer={decision.longer} short={decision.short_vote} "
        f"-> {decision.action} ({decision.reason}) | votes[{_fmt_votes(votes)}]"
    )


def _write_live_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _seed_events_from_journal(events_path: Path, capital_start: float) -> None:
    """Replay today's closed trades into live_events so the watcher has history."""
    day = datetime.now(IST).strftime("%Y-%m-%d")
    journal = OUTPUT_DIR / "paper" / f"transactions_{day}.csv"
    if not journal.exists():
        _append_event(
            events_path,
            f"[{_ist_clock()}] START paper capital Rs{capital_start:,.0f} - waiting for signals...",
        )
        return
    bal = capital_start
    lines: list[str] = [
        f"[{_ist_clock()}] START paper capital Rs{capital_start:,.0f} - replaying today's closed trades...",
    ]
    with journal.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            side = row.get("side", "?")
            sym = row.get("tradingsymbol") or row.get("option_key", "?")
            entry_px = float(row.get("entry_premium") or 0)
            exit_px = float(row.get("exit_premium") or 0)
            qty = int(float(row.get("qty") or 0))
            pnl_net = float(row.get("pnl_net") or 0)
            pnl_gross = float(row.get("pnl_gross") or 0)
            charges = float(row.get("charges_total") or 0)
            reason = row.get("reason", "")
            entry_raw = row.get("entry_ist") or ""
            exit_raw = row.get("exit_ist") or ""
            entry_ist = entry_raw[11:19] if len(entry_raw) >= 19 else entry_raw[-8:]
            exit_ist = exit_raw[11:19] if len(exit_raw) >= 19 else exit_raw[-8:]
            cost = entry_px * qty
            lines.append(
                f"[{entry_ist}] BUY  {side}  {sym}  @ Rs{entry_px:.1f} x {qty}  "
                f"(cost ~ Rs{cost:,.0f})  |  replay  |  balance Rs{bal:,.0f}"
            )
            bal += pnl_net
            lines.append(
                f"[{exit_ist}] SELL {side}  {sym}  @ Rs{exit_px:.1f}  "
                f"({reason})  |  gross {pnl_gross:+.0f}  charges Rs{charges:.0f}  "
                f"net {pnl_net:+.0f}  |  balance Rs{bal:,.0f}"
            )
    lines.append(f"[{_ist_clock()}] LIVE - continuing from balance Rs{bal:,.0f}")
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _maybe_bump_dry(buffers, step: int) -> None:
    import math

    ts = time.time()
    base = 52000.0 + 30.0 * math.sin(step / 15.0)
    buffers.push(TARGET_FUT, ts, base)
    from config import ATM_STRIKE_OFFSETS, BANK_NSE_SYMBOLS, NIFTY50_BUFFER

    for i, b in enumerate(BANK_NSE_SYMBOLS):
        buffers.push(b, ts, 1000.0 + i * 10 + 2.0 * math.sin(step / 15.0 + i * 0.1))
    buffers.push(NIFTY50_BUFFER, ts, 24500.0 + 10.0 * math.sin(step / 18.0))
    for off in ATM_STRIKE_OFFSETS:
        for itype in ("CE", "PE"):
            key = f"{itype}_{off}"
            prem = 200.0 - abs(off) * 20 + (8.0 if itype == "CE" else -8.0) * math.sin(step / 15.0)
            prem = max(5.0, prem)
            buffers.push(key, ts, prem)
            st = get_state()
            st.option_quotes[key] = {
                "ltp": prem,
                "bid": prem * 0.99,
                "ask": prem * 1.01,
                "oi": 5000,
                "ts": ts,
            }


def main() -> int:
    ap = argparse.ArgumentParser(description="Second-horizon paper CE/PE loop")
    ap.add_argument("--dry-run", action="store_true", help="Synthetic prices, no Kite")
    ap.add_argument("--seconds", type=int, default=0, help="Stop after N seconds (0=forever)")
    ap.add_argument("--ml", action="store_true", help="Enable River ML blend (Phase 2)")
    ap.add_argument("--numba", action="store_true", help="Force Numba kernels if installed")
    ap.add_argument(
        "--ignore-tod",
        action="store_true",
        help="Allow entries outside 9:20-15:10 IST (after-hours paper test)",
    )
    ap.add_argument(
        "--enforce-breaker",
        action="store_true",
        help="Enable daily loss breaker (OFF by default for paper simulation)",
    )
    ap.add_argument(
        "--no-unified",
        action="store_true",
        help="Disable min-history + live bank unified gate",
    )
    ap.add_argument(
        "--capital",
        type=float,
        default=STARTING_CAPITAL,
        help=f"Starting paper capital (default {STARTING_CAPITAL:.0f})",
    )
    args = ap.parse_args()

    if args.numba:
        cfg.USE_NUMBA = True
    if args.ml:
        cfg.USE_RIVER_ML = True
    if args.no_unified:
        cfg.USE_UNIFIED_CONTEXT = False

    st = get_state()
    if args.dry_run:
        seed_dry_run()
        print("DRY-RUN mode (synthetic ticks)")
    else:
        ok = start_stream()
        if not ok:
            print("Kite not configured. Use --dry-run or set .env / scripts/kite_login.py")
            return 1
        print(f"Stream started fut={st.fut_symbol} tokens={len(st.token_to_symbol)}")

    engine = PaperEngine(
        risk=RiskState(capital=float(args.capital)),
        lot_size=st.lot_size or 15,
        option_meta=st.option_meta,
        events_path=OUTPUT_DIR / "paper" / "live_events.txt",
    )
    status_path = OUTPUT_DIR / "paper" / "live_status.json"
    _seed_events_from_journal(engine.events_path, float(args.capital))
    # If journal already booked P&L, align capital to last journal balance
    day = datetime.now(IST).strftime("%Y-%m-%d")
    journal = OUTPUT_DIR / "paper" / f"transactions_{day}.csv"
    if journal.exists():
        with journal.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            booked = sum(float(r.get("pnl_net") or 0) for r in rows)
            # Carry cash forward from closed trades, but start a fresh risk day so
            # a prior daily_breaker does not freeze the live sim after restart.
            engine.risk.capital = float(args.capital) + booked
            engine.risk.day_pnl = 0.0
            engine.risk.trades_today = 0
            engine.day_gross = 0.0
            engine.day_charges = 0.0
            print(
                f"Journal replay: {len(rows)} closed trades, booked net {booked:+.0f} "
                f"-> carry capital Rs{engine.risk.capital:.0f} (day risk counters reset)"
            )

    print(f"Paper capital=Rs{engine.risk.capital:.0f}  (gross tracked; charges applied at each exit)")
    print(f"Live events -> {engine.events_path}")
    print("Watch in PowerShell:  .\\scripts\\watch_paper_sim.ps1")
    watchdog = LatencyWatchdog()
    weights = get_weight_tracker()
    river = maybe_load_bank(cfg.USE_RIVER_ML)
    cusum = CusumDetector()
    unified = UnifiedContext(refresh_sec=cfg.UNIFIED_REFRESH_SEC)
    unified.refresh(force=True)
    t0 = time.time()
    step = 0
    last_opt_refresh = 0.0
    last_vix_poll = 0.0
    last_chain_snap = 0.0
    last_rest_poll = 0.0
    last_fut_ltp = 0.0
    last_tick_event = 0.0
    last_unified_refresh = 0.0
    vix: float | None = 14.0 if args.dry_run else None

    if args.ignore_tod:
        print("TOD filter OFF (--ignore-tod)")
    ignore_breaker = not args.enforce_breaker
    if ignore_breaker:
        print("Daily loss breaker OFF (paper sim; use --enforce-breaker to enable)")
    else:
        print("Daily loss breaker ON (--enforce-breaker)")

    print(
        "horizons",
        HORIZONS_SEC,
        "entry",
        ENTRY_HORIZONS_SEC,
        "sticky",
        cfg.STICKY_HORIZONS_SEC,
        "min_hold",
        cfg.MIN_HOLD_SEC,
        "atm",
        cfg.ATM_STRIKE_OFFSETS,
        "charge_tp",
        cfg.CHARGE_TP_MULT,
        "exit_cd",
        cfg.COOLDOWN_AFTER_EXIT_SEC,
        "vix_gate",
        cfg.VIX_GATE_ENABLED,
        "ewma",
        cfg.USE_EWMA_RETURNS,
        "z",
        cfg.USE_ZSCORE_RETURNS,
        "adaptive",
        cfg.ADAPTIVE_WEIGHTS,
        "ml",
        bool(river),
        "nifty",
        cfg.SUBSCRIBE_NIFTY50,
        "cusum_gate",
        cfg.CUSUM_GATE_ENABLED,
        "unified",
        cfg.USE_UNIFIED_CONTEXT,
        "profit_target",
        cfg.DAILY_PROFIT_TARGET,
        "numba",
        cfg.USE_NUMBA and numba_available(),
    )
    try:
        while True:
            step += 1
            now = time.time()
            if args.seconds and (now - t0) >= args.seconds:
                break

            watchdog.start()

            if args.dry_run:
                _maybe_bump_dry(st.buffers, step)
            else:
                if now - last_fut_ltp >= FUT_LTP_POLL_SEC:
                    poll_fut_ltp()
                    last_fut_ltp = now
                # WS is primary; full REST quote as supplement
                if now - last_rest_poll >= REST_POLL_SEC:
                    poll_rest_snapshot()
                    last_rest_poll = now
                if now - last_opt_refresh > 60:
                    from src.stream import refresh_option_chain

                    refresh_option_chain()
                    last_opt_refresh = now
                    engine.lot_size = st.lot_size or engine.lot_size
                    engine.option_meta = st.option_meta
                if now - last_vix_poll >= VIX_POLL_SEC:
                    from src.kite_client import fetch_vix_ltp, get_kite, kite_configured

                    if kite_configured():
                        try:
                            vix = fetch_vix_ltp(get_kite())
                        except Exception:
                            pass
                    last_vix_poll = now

                if cfg.USE_UNIFIED_CONTEXT and now - last_unified_refresh >= cfg.UNIFIED_REFRESH_SEC:
                    try:
                        from src.kite_client import get_kite, kite_configured

                        kite = get_kite() if kite_configured() else None
                        unified.refresh(kite=kite)
                    except Exception:
                        unified.refresh(kite=None)
                    last_unified_refresh = now

            if now - last_chain_snap >= CHAIN_SNAPSHOT_SEC:
                spot = st.buffers.latest_price(TARGET_FUT)
                st.recorder.record_chain_snapshot(
                    st.option_quotes,
                    st.option_meta,
                    spot=spot,
                    vix=vix,
                    ts=now,
                )
                last_chain_snap = now

            feats = compute_horizon_features(st.buffers)
            z10 = feats[10].z_ret if 10 in feats else None
            cusum.update(z10 if z10 is not None else (feats[10].fut_ret if 10 in feats else None))
            rules = vote_all(feats)
            ml_votes = river.predict_votes(feats) if river else None
            votes = blend_votes(rules, ml_votes, RIVER_BLEND if river else 0.0)

            ret_map = {h: (feats[h].fut_ret if h in feats else None) for h in HORIZONS_SEC}
            weights.resolve(now, ret_map)
            for h, v in rules.items():
                weights.observe_vote(h, v.vote, now)
            if river:
                river.resolve(now, ret_map)
                river.queue_example(feats, now)

            if watchdog.suggest_numba and not cfg.USE_NUMBA and numba_available():
                cfg.USE_NUMBA = True
                print("latency streak high — auto-enabled Numba")
                watchdog.suggest_numba = False

            br30 = feats.get(30)
            live_br30 = br30.breadth.score if br30 else None
            unified_snap = unified.snapshot(live_br30) if cfg.USE_UNIFIED_CONTEXT else None

            decision = decide(
                votes,
                engine.position,
                engine.risk,
                st.option_quotes,
                now_ts=now,
                lot_size=engine.lot_size,
                dry_run=args.dry_run,
                vix=vix,
                cusum=cusum,
                ignore_tod=args.ignore_tod,
                ignore_breaker=ignore_breaker,
                unified_snap=unified_snap,
            )
            note = _predict_note(decision, votes)
            msg = engine.apply(decision, st.option_quotes, now_ts=now, predict_note=note)
            watchdog.stop()

            br10 = feats.get(10)
            breadth_s = f"{br10.breadth.score:+.2f}" if br10 else "?"
            unreal = engine.unrealized_pct(st.option_quotes)
            unreal_s = f"{unreal*100:+.1f}%" if unreal is not None else "-"
            ug = engine.unrealized_gross(st.option_quotes)
            ug_s = f"{ug:+.0f}" if ug is not None else "-"
            pos_s = (
                f"{engine.position.side}@{engine.position.entry_premium:.1f}x{engine.position.lots}"
                if engine.position
                else "FLAT"
            )
            fut = st.buffers.latest_price(TARGET_FUT)
            fut_s = f"{fut:.0f}" if fut else "?"
            buf_n = st.buffers.get(TARGET_FUT).size()
            breaker = -DAILY_LOSS_BREAKER_PCT * engine.risk.capital
            z10v = feats[10].z_ret if 10 in feats and feats[10].z_ret is not None else None
            z_s = f"{z10v:+.2f}" if z10v is not None else "-"
            vix_s = f"{vix:.1f}" if vix is not None else "-"

            if msg.startswith("ENTERED_") or msg.startswith("EXITED_"):
                print(f"*** {msg} | {note} | cap={engine.risk.capital:.0f}")

            print(
                f"[{time.strftime('%H:%M:%S')}] fut={fut_s} buf={buf_n}/{cfg.RING_SECONDS} vix={vix_s} "
                f"votes[{_fmt_votes(votes)}] br10={breadth_s} z10={z_s} "
                f"long={decision.longer} short={decision.short_vote} "
                f"act={decision.action}/{decision.reason} -> {msg} "
                f"pos={pos_s} u={unreal_s} ugross={ug_s} "
                f"dayGross={engine.day_gross:+.0f} chg={engine.day_charges:.0f} "
                f"dayNet={engine.risk.day_pnl:+.0f}/{breaker:.0f} "
                f"cap={engine.risk.capital:.0f} trades={engine.risk.trades_today} "
                f"{watchdog.status_line()}"
            )

            # Heartbeat for the PowerShell simulator view (every ~5s when flat / holding)
            if now - last_tick_event >= 5.0:
                plain = plain_prediction_line(votes, decision.action, decision.longer)
                if engine.position is None:
                    _append_event(
                        engine.events_path,
                        f"[{_ist_clock(now)}] TICK  fut={fut_s}  {plain}  "
                        f"|  FLAT  |  balance Rs{engine.risk.capital:,.0f}",
                    )
                else:
                    ug_net_hint = ""
                    if ug is not None and engine.estimated_open_charges():
                        est_chg = engine.estimated_open_charges().total
                        ug_net_hint = f"  est_net_after_exit~{ug - est_chg:+.0f}"
                    _append_event(
                        engine.events_path,
                        f"[{_ist_clock(now)}] HOLD  {pos_s}  ugross={ug_s}  u={unreal_s}{ug_net_hint}  "
                        f"{plain}  |  balance Rs{engine.risk.capital:,.0f}",
                    )
                last_tick_event = now

            _write_live_status(
                status_path,
                {
                    "ist": datetime.now(IST).isoformat(timespec="seconds"),
                    "fut": fut,
                    "buf_n": buf_n,
                    "buf_cap": cfg.RING_SECONDS,
                    "vix": vix,
                    "votes": _fmt_votes(votes),
                    "confidence_up_pct": compute_confidence(votes, "BUY"),
                    "confidence_down_pct": compute_confidence(votes, "SELL"),
                    "plain_prediction": plain_prediction_line(
                        votes, decision.action, decision.longer
                    ),
                    "longer": decision.longer,
                    "short": decision.short_vote,
                    "action": decision.action,
                    "reason": decision.reason,
                    "msg": msg,
                    "position": pos_s,
                    "unrealized_pct": unreal_s,
                    "unrealized_gross": ug_s,
                    "day_gross": engine.day_gross,
                    "day_charges": engine.day_charges,
                    "day_net": engine.risk.day_pnl,
                    "capital": engine.risk.capital,
                    "trades_today": engine.risk.trades_today,
                    "breaker": breaker,
                    "unified": unified_snap.note if unified_snap else None,
                    "unified_aligned_up": unified_snap.aligned_up if unified_snap else None,
                    "unified_aligned_down": unified_snap.aligned_down if unified_snap else None,
                },
            )

            if step % 30 == 0 or st.recorder.needs_flush():
                st.recorder.flush()
                if step % 60 == 0:
                    print(f"  weights[{weights.summary()}]" + (f" river[{river.summary()}]" if river else ""))

            time.sleep(LOOP_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        st.recorder.record_chain_snapshot(
            st.option_quotes, st.option_meta, spot=st.buffers.latest_price(TARGET_FUT), vix=vix, flush_chain_file=True
        )
        st.recorder.flush()
        if river:
            path = river.save()
            print(f"River models saved -> {path}")
        # Force flat at stop so charges land on open position
        if engine.position is not None:
            engine.apply(
                PolicyDecision("EXIT", "session_end", "FLAT", "FLAT"),
                st.option_quotes,
                now_ts=time.time(),
                predict_note="session end",
            )
        print(engine.session_summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())