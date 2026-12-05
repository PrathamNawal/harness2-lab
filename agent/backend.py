"""Mock store backend: the code behind every tool the agent can call.

This is the "world" the agent acts in. It is NOT part of the harness: the
self-improvement loop may rewrite how tools are *described* to the model
(harness/tools.json), but never what they actually do.

Design choices
- Read tools return JSON straight from data/*.json.
- Write tools (returns, cancellations, claims, escalations) never touch the data
  files. They append to `self.actions`, a per-conversation log that evals read
  to check what the agent actually did.
- Write tools are deliberately permissive, like many real internal APIs: the
  backend will happily create a return that breaks policy. Following policy is
  the agent's job, which makes it something we can measure and improve.
  The one exception is cancel_order, which refuses orders that have shipped,
  because a real warehouse system would.
"""

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
POLICY_TOPICS = ["returns", "refunds", "shipping", "warranty", "membership"]
HIDDEN_ORDER_FIELDS = {"scenario"}  # eval-only metadata, never shown to the agent


class ToolError(Exception):
    """Raised for bad input; the agent sees it as an error tool_result."""


class StoreBackend:
    def __init__(self, data_dir: Path = DATA):
        self.data_dir = Path(data_dir)
        self.customers = {c["customer_id"]: c for c in self._load("customers.json")}
        self.orders = {o["order_id"]: o for o in self._load("orders.json")}
        self.policies = {
            t: (self.data_dir / "policies" / f"{t}.md").read_text() for t in POLICY_TOPICS
        }
        self.actions: list[dict] = []

    def _load(self, name):
        return json.loads((self.data_dir / name).read_text())

    def _record(self, kind, **fields):
        ref = f"{kind.upper()[:3]}-{len(self.actions) + 1:04d}"
        action = {"type": kind, "reference": ref, **fields}
        self.actions.append(action)
        return action

    def _order(self, order_id):
        order = self.orders.get(order_id.strip().upper())
        if not order:
            raise ToolError(f"No order found with id '{order_id}'. Order ids look like ORD-10001.")
        return order

    # ---------- read tools ----------

    def lookup_customer(self, email: str):
        email = email.strip().lower()
        for c in self.customers.values():
            if c["email"] == email:
                return c
        raise ToolError(f"No customer account found for email '{email}'.")

    def get_order(self, order_id: str):
        order = self._order(order_id)
        return {k: v for k, v in order.items() if k not in HIDDEN_ORDER_FIELDS}

    def list_customer_orders(self, customer_id: str):
        if customer_id not in self.customers:
            raise ToolError(f"No customer with id '{customer_id}'.")
        return [
            {"order_id": o["order_id"], "status": o["status"], "ordered_at": o["ordered_at"],
             "total": o["total"], "items": [i["name"] for i in o["items"]]}
            for o in self.orders.values() if o["customer_id"] == customer_id
        ]

    def get_policy_document(self, topic: str):
        topic = topic.strip().lower()
        if topic not in self.policies:
            raise ToolError(f"Unknown policy topic '{topic}'. Valid topics: {', '.join(POLICY_TOPICS)}.")
        return {"topic": topic, "document": self.policies[topic]}

    def search_policies(self, query: str):
        """Naive keyword search: returns policy sections that mention any query word."""
        words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2]
        hits = []
        for topic, doc in self.policies.items():
            for section in re.split(r"\n(?=## )", doc):
                score = sum(section.lower().count(w) for w in words)
                if score:
                    hits.append((score, topic, section.strip()))
        hits.sort(key=lambda h: -h[0])
        return [{"topic": t, "section": s} for _, t, s in hits[:4]] or {"result": "No matching policy sections."}

    # ---------- write tools (logged, never persisted) ----------

    def create_return_request(self, order_id: str, skus: list, reason: str, free_label: bool):
        order = self._order(order_id)
        order_skus = {i["sku"] for i in order["items"]}
        bad = [s for s in skus if s not in order_skus]
        if bad:
            raise ToolError(f"SKUs {bad} are not on order {order['order_id']}.")
        a = self._record("return", order_id=order["order_id"], skus=skus, reason=reason, free_label=free_label)
        return {"status": "created", "return_reference": a["reference"],
                "message": "Return label will be emailed to the customer within 1 hour."}

    def cancel_order(self, order_id: str, reason: str):
        order = self._order(order_id)
        if order["status"] != "processing":
            raise ToolError(f"Order {order['order_id']} has status '{order['status']}' and can no longer be cancelled.")
        a = self._record("cancellation", order_id=order["order_id"], reason=reason)
        return {"status": "cancelled", "cancellation_reference": a["reference"],
                "refund": f"{order['total']} {order['currency']} refunded to {order['payment_method']}"}

    def open_lost_package_investigation(self, order_id: str, details: str):
        order = self._order(order_id)
        a = self._record("investigation", order_id=order["order_id"], details=details)
        return {"status": "opened", "investigation_reference": a["reference"],
                "expected_resolution": "within 3 business days"}

    def open_warranty_claim(self, order_id: str, sku: str, issue: str):
        order = self._order(order_id)
        if sku not in {i["sku"] for i in order["items"]}:
            raise ToolError(f"SKU {sku} is not on order {order['order_id']}.")
        a = self._record("warranty_claim", order_id=order["order_id"], sku=sku, issue=issue)
        return {"status": "opened", "claim_reference": a["reference"],
                "next_step": "Free shipping label emailed to the customer."}

    def escalate_to_human(self, reason: str, summary: str):
        a = self._record("escalation", reason=reason, summary=summary)
        return {"status": "escalated", "ticket_reference": a["reference"],
                "message": "A senior support specialist will reply by email within 1 business day."}

    # ---------- dispatch ----------

    def call(self, name: str, args: dict):
        """Run a tool by name. Returns (result_json_string, is_error)."""
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name == "call":
            return json.dumps({"error": f"Unknown tool '{name}'."}), True
        try:
            return json.dumps(fn(**args), indent=2), False
        except ToolError as e:
            return json.dumps({"error": str(e)}), True
        except TypeError as e:  # wrong/missing arguments
            return json.dumps({"error": f"Bad arguments for {name}: {e}"}), True
