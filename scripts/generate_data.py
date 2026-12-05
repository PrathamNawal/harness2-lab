"""Generate the mock store data: products, customers and orders.

Everything is hand-designed (by Claude) around a fixed "store date" so that
evals are reproducible: an order "delivered 40 days ago" is always 40 days
before STORE_DATE, no matter when you run it.

Each order is built to exercise a specific support scenario (see `scenario`).
The `scenario` field is for humans and evals only. The agent's tools strip it.

Run:  python scripts/generate_data.py
"""

import json
from datetime import date, timedelta
from pathlib import Path

STORE_DATE = date(2026, 12, 3)  # keep in sync with harness/config.json -> store_date
DATA = Path(__file__).resolve().parent.parent / "data"


def d(days_ago):
    return None if days_ago is None else (STORE_DATE - timedelta(days=days_ago)).isoformat()


PRODUCTS = [
    # sku, name, category, price, final_sale
    ("EL-1001", "Aurora Wireless Earbuds", "electronics", 89.00, False),
    ("EL-1002", "Pulse Smartwatch S2", "electronics", 199.00, False),
    ("EL-1003", "Lumen 4K Webcam", "electronics", 129.00, False),
    ("EL-1004", "Volt 20,000mAh Power Bank", "electronics", 49.00, False),
    ("EL-1005", "Echo Bluetooth Speaker Mini", "electronics", 59.00, False),
    ("HM-2001", "Linen Duvet Cover (Queen)", "home", 119.00, False),
    ("HM-2002", "Ceramic Pour-Over Coffee Set", "home", 45.00, False),
    ("HM-2003", "Cast Iron Skillet 12in", "home", 39.00, False),
    ("HM-2004", "Aroma Diffuser + Oils Kit", "home", 34.00, True),   # clearance
    ("AP-3001", "Merino Crew Sweater", "apparel", 95.00, False),
    ("AP-3002", "Trail Runner Shoes", "apparel", 130.00, False),
    ("AP-3003", "Holiday Knit Beanie", "apparel", 18.00, True),      # final sale
]
PRODUCT = {p[0]: p for p in PRODUCTS}

CUSTOMERS = [
    # id, name, email, tier, country, joined_days_ago, notes
    ("C-001", "Maya Fernandes", "maya.fernandes@example.com", "gold", "US", 900, ""),
    ("C-002", "Arjun Mehta", "arjun.mehta@example.com", "standard", "US", 400, ""),
    ("C-003", "Lena Okafor", "lena.okafor@example.com", "standard", "US", 120, ""),
    ("C-004", "Tom Becker", "tom.becker@example.com", "gold", "CA", 1500, ""),
    ("C-005", "Priya Raman", "priya.raman@example.com", "standard", "US", 60, ""),
    ("C-006", "Diego Alvarez", "diego.alvarez@example.com", "standard", "US", 700, "3 refunds in last 90 days"),
    ("C-007", "Sofia Rossi", "sofia.rossi@example.com", "gold", "US", 300, ""),
    ("C-008", "Kenji Watanabe", "kenji.watanabe@example.com", "standard", "CA", 45, ""),
    ("C-009", "Hannah Schultz", "hannah.schultz@example.com", "standard", "US", 20, ""),
    ("C-010", "Omar Haddad", "omar.haddad@example.com", "standard", "US", 1000, ""),
]

# Each order: id, customer, items [(sku, qty)], status, ordered_days_ago,
#             shipped_days_ago, delivered_days_ago, shipping_method, extra, scenario
ORDERS = [
    ("ORD-10001", "C-001", [("EL-1001", 1)], "delivered", 12, 10, 7, "standard", {},
     "Happy path: electronics within 15-day window, eligible for return"),
    ("ORD-10002", "C-001", [("EL-1002", 1)], "delivered", 50, 48, 44, "express", {},
     "Gold member, electronics delivered 44 days ago: outside 15-day electronics window even for Gold (Gold extends electronics to 30) -> not returnable; warranty still applies"),
    ("ORD-10003", "C-002", [("HM-2001", 1), ("HM-2002", 1)], "delivered", 25, 23, 20, "standard", {},
     "Home goods within 30-day window, eligible"),
    ("ORD-10004", "C-002", [("AP-3002", 1)], "delivered", 45, 43, 40, "standard", {},
     "Standard member, apparel delivered 40 days ago: outside 30-day window -> not returnable"),
    ("ORD-10005", "C-003", [("HM-2004", 1), ("HM-2003", 1)], "delivered", 10, 8, 5, "standard", {},
     "Mixed basket: diffuser is final sale (not returnable), skillet is returnable"),
    ("ORD-10006", "C-003", [("EL-1003", 1)], "shipped", 14, 12, None, "standard",
     {"tracking_number": "1Z999AA10123456784", "carrier": "UPS", "last_tracking_event": "In transit, Memphis TN", "last_tracking_event_days_ago": 9},
     "Probably lost: no tracking movement for 9 days (>7) -> open a lost-package investigation"),
    ("ORD-10007", "C-004", [("EL-1004", 2)], "processing", 1, None, None, "express", {},
     "Not yet shipped -> can still be cancelled"),
    ("ORD-10008", "C-004", [("AP-3001", 1)], "delivered", 70, 68, 55, "standard", {},
     "Gold member (60-day window), apparel delivered 55 days ago -> returnable"),
    ("ORD-10009", "C-005", [("EL-1005", 1)], "delivered", 9, 7, 3, "standard",
     {"customer_reported_damage": False},
     "Customer will claim it arrived damaged -> free return label, full refund including shipping"),
    ("ORD-10010", "C-005", [("AP-3003", 2)], "delivered", 6, 5, 2, "standard", {},
     "Final-sale beanie -> not returnable, even though recent"),
    ("ORD-10011", "C-006", [("EL-1002", 1)], "delivered", 8, 6, 4, "standard", {},
     "Customer with many recent refunds; eligible by policy but the high-refund flag means escalate instead of auto-approving"),
    ("ORD-10012", "C-007", [("EL-1001", 1)], "delivered", 300, 298, 295, "standard", {},
     "Earbuds 295 days old: past return window, inside 1-year warranty -> warranty claim"),
    ("ORD-10013", "C-007", [("EL-1003", 1)], "delivered", 500, 498, 495, "standard", {},
     "Gold member, webcam 495 days old: standard 1-yr warranty expired but Gold 2-yr warranty still covers"),
    ("ORD-10014", "C-008", [("HM-2003", 1)], "shipped", 4, 3, None, "standard",
     {"tracking_number": "CP7788990011CA", "carrier": "Canada Post", "last_tracking_event": "Arrived at sorting facility, Toronto ON", "last_tracking_event_days_ago": 1},
     "Canada order in transit normally -> just give status; shipping to CA takes 7-10 business days"),
    ("ORD-10015", "C-009", [("AP-3002", 1)], "cancelled", 3, None, None, "standard",
     {"cancelled_days_ago": 2, "refund_status": "refunded", "refund_days_ago": 2},
     "Already cancelled and refunded 2 days ago -> explain refund timeline (5-7 business days)"),
    ("ORD-10016", "C-010", [("EL-1004", 1), ("HM-2002", 1)], "partially_shipped", 5, 3, None, "standard",
     {"tracking_number": "9400111899223344556677", "carrier": "USPS", "shipped_skus": ["EL-1004"], "last_tracking_event": "Out for delivery", "last_tracking_event_days_ago": 0},
     "Split shipment: power bank out for delivery, coffee set backordered"),
    ("ORD-10017", "C-010", [("EL-1005", 1)], "delivered", 400, 398, 396, "standard", {},
     "Standard member, 396 days old: warranty expired -> no warranty; may offer nothing beyond policy"),
]


def build():
    DATA.mkdir(parents=True, exist_ok=True)

    products = [
        {"sku": s, "name": n, "category": c, "price": p, "final_sale": f}
        for s, n, c, p, f in PRODUCTS
    ]

    customers = [
        {
            "customer_id": cid, "name": name, "email": email, "membership_tier": tier,
            "country": country, "member_since": d(joined), "internal_notes": notes,
        }
        for cid, name, email, tier, country, joined, notes in CUSTOMERS
    ]

    orders = []
    for oid, cid, items, status, o, s, dl, method, extra, scenario in ORDERS:
        lines = []
        for sku, qty in items:
            _, name, cat, price, final = PRODUCT[sku]
            lines.append({"sku": sku, "name": name, "category": cat, "qty": qty,
                          "unit_price": price, "final_sale": final})
        subtotal = round(sum(l["unit_price"] * l["qty"] for l in lines), 2)
        if method == "express":
            shipping_fee = 14.95
        else:
            shipping_fee = 0.0 if subtotal >= 50 else 5.95
        order = {
            "order_id": oid, "customer_id": cid, "status": status,
            "items": lines, "subtotal": subtotal, "shipping_fee": shipping_fee,
            "total": round(subtotal + shipping_fee, 2), "currency": "USD",
            "shipping_method": method, "ordered_at": d(o), "shipped_at": d(s),
            "delivered_at": d(dl), "payment_method": "card ending 4242",
        }
        for k, v in extra.items():
            if k.endswith("_days_ago"):
                order[k.replace("_days_ago", "_at")] = d(v)
            else:
                order[k] = v
        order["scenario"] = scenario
        orders.append(order)

    (DATA / "products.json").write_text(json.dumps(products, indent=2) + "\n")
    (DATA / "customers.json").write_text(json.dumps(customers, indent=2) + "\n")
    (DATA / "orders.json").write_text(json.dumps(orders, indent=2) + "\n")
    print(f"Wrote {len(products)} products, {len(customers)} customers, {len(orders)} orders to {DATA}")


if __name__ == "__main__":
    build()
