"""Optional real Zerodha order placement — OFF unless LIVE_ORDERS.enabled."""

from __future__ import annotations

from pathlib import Path

from config import LIVE_ORDERS, TRADING
from src.kite_client import get_kite, kite_configured

ORDER_LOG = Path("output") / "live" / "live_orders.csv"


def live_orders_enabled() -> bool:
    return bool(LIVE_ORDERS.get("enabled", False)) and kite_configured()


def _append_log(row: dict) -> None:
    ORDER_LOG.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "action,tradingsymbol,transaction,quantity,order_id,status,message\n"
    )
    if not ORDER_LOG.exists():
        ORDER_LOG.write_text(header, encoding="utf-8")
    line = (
        f"{row.get('action','')},{row.get('tradingsymbol','')},"
        f"{row.get('transaction','')},{row.get('quantity',0)},"
        f"{row.get('order_id','')},{row.get('status','')},"
        f"\"{str(row.get('message','')).replace(chr(34), '')}\"\n"
    )
    with ORDER_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line)


def place_option_buy(tradingsymbol: str, lots: int | None = None) -> dict:
    """
    BUY 1 lot (or N) of BANKNIFTY CE/PE at market (MIS).
    Requires LIVE_ORDERS['enabled'] = True.
    """
    if not live_orders_enabled():
        return {
            "action": "SKIP",
            "tradingsymbol": tradingsymbol,
            "status": "disabled",
            "message": "LIVE_ORDERS.enabled is False — paper only",
        }

    if not tradingsymbol:
        return {"action": "SKIP", "status": "error", "message": "no symbol"}

    qty_lots = lots or LIVE_ORDERS.get("quantity_lots", 1)
    quantity = int(qty_lots) * int(TRADING["lot_size"])

    try:
        kite = get_kite()
        order_id = kite.place_order(
            variety=kite.VARIETY_REGULAR,
            exchange=kite.EXCHANGE_NFO,
            tradingsymbol=tradingsymbol,
            transaction_type=kite.TRANSACTION_TYPE_BUY,
            quantity=quantity,
            product=LIVE_ORDERS.get("product", "MIS"),
            order_type=LIVE_ORDERS.get("order_type", "MARKET"),
            tag=LIVE_ORDERS.get("tag", "BNFPRED")[:20],
        )
        row = {
            "action": "BUY",
            "tradingsymbol": tradingsymbol,
            "transaction": "BUY",
            "quantity": quantity,
            "order_id": order_id,
            "status": "placed",
            "message": "ok",
        }
        _append_log(row)
        return row
    except Exception as exc:
        row = {
            "action": "BUY",
            "tradingsymbol": tradingsymbol,
            "transaction": "BUY",
            "quantity": quantity,
            "order_id": "",
            "status": "error",
            "message": str(exc),
        }
        _append_log(row)
        return row


def place_option_sell(tradingsymbol: str, lots: int | None = None) -> dict:
    """SELL/exit long option at market (MIS). Requires LIVE_ORDERS enabled."""
    if not live_orders_enabled():
        return {
            "action": "SKIP",
            "tradingsymbol": tradingsymbol,
            "status": "disabled",
            "message": "LIVE_ORDERS.enabled is False — paper only",
        }

    if not tradingsymbol:
        return {"action": "SKIP", "status": "error", "message": "no symbol"}

    qty_lots = lots or LIVE_ORDERS.get("quantity_lots", 1)
    quantity = int(qty_lots) * int(TRADING["lot_size"])

    try:
        kite = get_kite()
        order_id = kite.place_order(
            variety=kite.VARIETY_REGULAR,
            exchange=kite.EXCHANGE_NFO,
            tradingsymbol=tradingsymbol,
            transaction_type=kite.TRANSACTION_TYPE_SELL,
            quantity=quantity,
            product=LIVE_ORDERS.get("product", "MIS"),
            order_type=LIVE_ORDERS.get("order_type", "MARKET"),
            tag=LIVE_ORDERS.get("tag", "BNFPRED")[:20],
        )
        row = {
            "action": "SELL",
            "tradingsymbol": tradingsymbol,
            "transaction": "SELL",
            "quantity": quantity,
            "order_id": order_id,
            "status": "placed",
            "message": "ok",
        }
        _append_log(row)
        return row
    except Exception as exc:
        row = {
            "action": "SELL",
            "tradingsymbol": tradingsymbol,
            "transaction": "SELL",
            "quantity": quantity,
            "order_id": "",
            "status": "error",
            "message": str(exc),
        }
        _append_log(row)
        return row


def format_order_event(event: dict) -> str:
    if event.get("status") == "disabled":
        return ""
    return (
        f"  LIVE ORDER {event.get('action')} {event.get('tradingsymbol')} "
        f"qty={event.get('quantity')} status={event.get('status')} "
        f"id={event.get('order_id') or '-'} {event.get('message', '')}"
    )
