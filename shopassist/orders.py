"""Mock order system the assistant reaches through tool calls.

In production these would be calls to the real order and returns APIs. The point is
that order facts always come from a system of record, never from the LLM itself.
"""
from datetime import date, timedelta

RETURN_WINDOW_DAYS = 30
_today = date.today()

ORDERS = {
    "AG1001": {"status": "Delivered", "item": "Puma Men Black Running Shoes",
               "delivered_on": _today - timedelta(days=5)},
    "AG1002": {"status": "Out for delivery", "item": "Nike Women Blue Tshirt",
               "eta": _today},
    "AG1003": {"status": "Delivered", "item": "Fossil Men Brown Watch",
               "delivered_on": _today - timedelta(days=45)},
    "AG1004": {"status": "Processing", "item": "Mango Women Red Dress",
               "eta": _today + timedelta(days=3)},
}


def get_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return {"found": False, "message": f"No order found with ID {order_id}."}
    out = {"found": True, "order_id": order_id.upper(), "item": order["item"], "status": order["status"]}
    for key in ("delivered_on", "eta"):
        if key in order:
            out[key] = order[key].isoformat()
    return out


def start_return(order_id: str, reason: str = "") -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return {"ok": False, "message": f"No order found with ID {order_id}."}
    if order["status"] != "Delivered":
        return {"ok": False, "message": "Returns can start only after the order is delivered."}
    days = (_today - order["delivered_on"]).days
    if days > RETURN_WINDOW_DAYS:
        return {"ok": False, "message": f"Delivered {days} days ago, outside the {RETURN_WINDOW_DAYS}-day return window."}
    return {"ok": True, "return_id": f"RT-{order_id.upper()}", "item": order["item"],
            "message": "Return created. A courier pickup will be scheduled.", "reason": reason}
