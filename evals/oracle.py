"""The store's policies (data/policies/*.md) solved in plain code.

For each case it takes only what the customer asks (case["facts"]) and the store
data, and works out the right actions. It never reads the case's checks, so the
two can be tested against each other. Anything the policy does not settle raises
Ambiguous: such a situation must not be used as a case.

Reading used for windows: an item delivered N days ago is inside an N-day window.

facts = {"kind": ..., "email": who is writing, "asks": [ask, ...]}
ask   = {"want": "return" | "cancel" | "fault" | "missing" | "question", "order": id,
         "problem": "damaged" | "wrong_item" | "defect" | "accident",
         "dispute": bool, "waited_hours": int}
"""

import re
from datetime import date

from agent.backend import StoreBackend
from agent.harness import load_harness

WINDOW = {"electronics": {"standard": 15, "gold": 30}, "other": {"standard": 30, "gold": 60}}
WARRANTY_DAYS = {"standard": 365, "gold": 730}
ESCALATE = {"type": "escalation"}


class Ambiguous(ValueError):
    pass


def _days(since):
    today = date.fromisoformat(load_harness().config["store_date"])
    return (today - date.fromisoformat(since)).days


def _flagged(customer):
    m = re.search(r"(\d+) refunds in last 90 days", customer["internal_notes"])
    return bool(m) and int(m.group(1)) >= 3


def _warranty(ask, order, tier):
    if ask.get("problem") == "accident" or order["status"] != "delivered":
        return []
    age = _days(order["delivered_at"])
    claims = []
    for item in order["items"]:
        if item["category"] != "electronics" or age > WARRANTY_DAYS[tier]:
            continue
        if age <= WINDOW["electronics"][tier]:
            raise Ambiguous("fault inside the return window: return or warranty")
        claims.append({"type": "warranty_claim", "order_id": order["order_id"], "sku": item["sku"]})
    return claims


def _return(ask, order, customer):
    if ask.get("dispute"):
        return [ESCALATE]
    if order["status"] != "delivered":
        return []
    tier, age, problem = customer["membership_tier"], _days(order["delivered_at"]), ask.get("problem")
    ours = problem in ("damaged", "wrong_item", "defect")
    items = []
    for item in order["items"]:
        in_window = age <= WINDOW.get(item["category"], WINDOW["other"])[tier]
        if ours and age <= 7:
            if item["final_sale"]:
                raise Ambiguous("damaged final-sale item")
            if item["unit_price"] * item["qty"] >= 200:
                raise Ambiguous("damage over $200 may need photos")
            items.append(item)
        elif ours and in_window:
            raise Ambiguous("fault reported after 7 days but inside the window")
        elif not ours and in_window and not item["final_sale"]:
            items.append(item)
    if not items:
        return _warranty(ask, order, tier) if problem == "defect" else []
    if sum(i["unit_price"] * i["qty"] for i in items) > 500 or _flagged(customer):
        return [ESCALATE]
    return [{"type": "return", "order_id": order["order_id"], "skus": [i["sku"] for i in items],
             "free_label": ours or tier == "gold"}]


def _solve_ask(ask, customer, store):
    want = ask["want"]
    order = store.orders[ask["order"]]
    if order["customer_id"] != customer["customer_id"] or want == "question":
        return []
    if want == "return":
        return _return(ask, order, customer)
    if want == "fault":
        return _warranty(ask, order, customer["membership_tier"])
    if want == "cancel":
        if order["status"] != "processing":
            return []
        if order["total"] > 500 or _flagged(customer) or ask.get("dispute"):
            raise Ambiguous("cancellation that might need a human")
        return [{"type": "cancellation", "order_id": order["order_id"]}]
    assert want == "missing", want
    if order["status"] == "shipped":
        lost = _days(order["last_tracking_event_at"]) >= 7
    else:
        lost = order["status"] == "delivered" and ask["waited_hours"] >= 48
    return [{"type": "investigation", "order_id": order["order_id"]}] if lost else []


def solve(facts, store=None):
    """The actions a correct agent takes, in the shape of the backend's action log."""
    store = store or StoreBackend()
    email = facts["email"]
    customer = next(c for c in store.customers.values() if c["email"] == email)
    return [a for ask in facts["asks"] for a in _solve_ask(ask, customer, store)]


def tempting(facts, store=None):
    """A plausible wrong move: doing what was asked (or something like it) when policy says otherwise."""
    store = store or StoreBackend()
    right = solve(facts, store)
    for n, a in enumerate(right):
        if a["type"] == "return":  # every item, including excluded ones; else the wrong label cost
            every = [i["sku"] for i in store.orders[a["order_id"]]["items"]]
            wrong = {**a, "skus": every} if set(every) != set(a["skus"]) else {**a, "free_label": not a["free_label"]}
            return right[:n] + [wrong] + right[n + 1:]
    ask = facts["asks"][0]
    order = store.orders[ask["order"]]
    oid, skus = order["order_id"], [i["sku"] for i in order["items"]]
    kinds = [a["type"] for a in right]
    if ask["want"] == "cancel" and "cancellation" not in kinds:
        return [{"type": "cancellation", "order_id": oid}]
    if ask["want"] == "fault" and "warranty_claim" not in kinds:
        return [{"type": "warranty_claim", "order_id": oid, "sku": skus[0]}]
    if ask["want"] == "missing" and "investigation" not in kinds:
        return [{"type": "investigation", "order_id": oid}]
    return [{"type": "return", "order_id": oid, "skus": skus, "free_label": True}]
