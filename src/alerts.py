"""Desktop and console alerts for live trade signals."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from config import MONITOR
from src.live_predict import LiveSignal

ALERT_DIR = Path("output") / "live"
ALERT_LOG = ALERT_DIR / "signals_today.csv"
ALERT_JSONL = ALERT_DIR / "alerts.jsonl"


def _ensure_dirs() -> None:
    ALERT_DIR.mkdir(parents=True, exist_ok=True)


def _csv_header() -> str:
    return (
        "logged_at,bar_time,instrument,lean_action,strength,direction,confidence,"
        "banknifty_close,take_trade,note\n"
    )


def log_signal(signal: LiveSignal) -> None:
    """Append every poll to today's signal log."""
    _ensure_dirs()
    row = (
        f"{signal.data_as_of},{signal.bar_time_ist},BANKNIFTY_FUT,"
        f"{signal.lean_action},{signal.strength},{signal.direction},"
        f"{signal.confidence:.4f},{signal.banknifty_close:.2f},"
        f"{signal.take_trade},\"{signal.note.replace(chr(34), chr(39))}\"\n"
    )
    if not ALERT_LOG.exists():
        ALERT_LOG.write_text(_csv_header(), encoding="utf-8")
    with ALERT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(row)


def trade_action(signal: LiveSignal) -> str:
    """Strong 80% mode action only."""
    if not signal.take_trade:
        return "WAIT"
    return "BUY" if signal.pred_up == 1 else "SELL"


def should_alert(signal: LiveSignal, alert_threshold: float | None = None) -> bool:
    """Fire alert when confidence meets user threshold (default 65%)."""
    threshold = alert_threshold or MONITOR["alert_confidence_threshold"]
    return signal.confidence >= threshold


def _option_trade_line(signal: LiveSignal) -> str:
    """Human-readable CE/PE pick (BUY/SELL on index = buy CE/PE, not futures)."""
    opt_side = "CE" if signal.pred_up == 1 else "PE"
    if signal.has_option_data and signal.recommended_option:
        budget = _strike_budget_inr()
        affordable = (
            "fits budget"
            if signal.option_cost_inr <= budget
            else "over budget — see runners-up"
        )
        return (
            f"BUY {opt_side}: {signal.recommended_option} "
            f"@ Rs {signal.option_ltp:.2f} "
            f"(~Rs {signal.option_cost_inr:,.0f}/lot, {affordable})\n"
            f"Strike {signal.option_strike:,.0f} | {signal.strike_pick_reason}"
        )
    return (
        f"BUY {opt_side} on nearest weekly expiry "
        f"(Kite login required for strike pick)\n"
        f"Index {signal.banknifty_close:,.2f} — "
        f"{'calls' if signal.pred_up == 1 else 'puts'} gain if BNF moves "
        f"{signal.direction.lower()} next 2 min"
    )


def _strike_budget_inr() -> float:
    from config import PAPER_CAPITALS, STRIKE_SELECT

    caps = PAPER_CAPITALS.get("balances") or []
    if caps:
        return float(caps[0]) * float(PAPER_CAPITALS.get("cash_deploy_frac", 0.80))
    return float(STRIKE_SELECT.get("balance_inr", 5000))


def send_trade_alert(signal: LiveSignal) -> None:
    """Fire desktop + console alert for moderate (65%+) or strong (85%+) setups."""
    opt_side = "CE" if signal.pred_up == 1 else "PE"
    action = f"BUY {opt_side}"
    tag = signal.strength
    title = f"BANKNIFTY {action} [{tag}] — {signal.confidence:.0%}"
    body = (
        f"{_option_trade_line(signal)}\n"
        f"BNF {signal.banknifty_close:,.2f} | predict {signal.direction} next 2 min\n"
        f"bar {signal.bar_time_ist} | {signal.note}"
    )

    _ensure_dirs()
    entry = {
        "logged_at": datetime.now().isoformat(),
        "action": action,
        "strength": tag,
        **signal.to_dict(),
    }
    with ALERT_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")

    print("\n" + "!" * 60, flush=True)
    print(f"  ALERT: {title}", flush=True)
    print(f"  {body}", flush=True)
    print("!" * 60 + "\n", flush=True)

    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:
        pass

    _windows_toast(title, body.replace("\n", " | "))
    if tag == "STRONG":
        _windows_beep()
    else:
        _windows_beep(soft=True)


def format_poll_line(signal: LiveSignal) -> str:
    """One-line status for every 30s poll."""
    src = signal.fut_symbol or "index"
    line = (
        f"  {'BUY CE' if signal.pred_up == 1 else 'BUY PE'} | {src} {signal.banknifty_close:,.2f} | "
        f"conf {signal.confidence:.1%} [{signal.strength}] | "
        f"{signal.direction} 2m | bar {signal.bar_time_ist} | "
        f"via {signal.data_source} | "
        f"regime={'OK' if signal.regime_ok else 'no'} | "
        f"agree={'yes' if signal.models_agree else 'no'}"
    )
    if signal.has_option_data and signal.recommended_option:
        line += f" | BUY {signal.recommended_option} Rs{signal.option_cost_inr:,.0f}"
    return line


def _windows_beep(soft: bool = False) -> None:
    try:
        import winsound

        if soft:
            winsound.Beep(660, 250)
        else:
            winsound.Beep(880, 400)
            winsound.Beep(1100, 400)
    except Exception:
        pass


def _windows_toast(title: str, message: str) -> None:
    """Show Windows notification without extra packages."""
    safe_title = title.replace("'", "''").replace('"', '`"')
    safe_msg = message.replace("'", "''").replace('"', '`"')[:240]
    ps = f"""
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
    [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
    $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
    $xml.LoadXml(@"
    <toast>
      <visual>
        <binding template="ToastText02">
          <text id="1">{safe_title}</text>
          <text id="2">{safe_msg}</text>
        </binding>
      </visual>
      <audio src="ms-winsoundevent:Notification.Default"/>
    </toast>
"@)
    $toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("Bank Nifty Predictor").Show($toast)
    """
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            timeout=8,
            check=False,
        )
    except Exception:
        pass
