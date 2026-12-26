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
    # added for the train / heldout eval cases
    ("EL-1006", "Nimbus Noise-Cancelling Headphones", "electronics", 149.00, False),
    ("EL-1007", "Orbit 10in Tablet", "electronics", 329.00, False),
    ("EL-1008", "Vista 55in 4K TV", "electronics", 649.00, False),
    ("EL-1009", "Nova 14 Laptop", "electronics", 899.00, False),
    ("EL-1010", "Halo Fitness Band", "electronics", 59.00, False),
    ("EL-1011", "Drift Portable Projector", "electronics", 479.00, False),
    ("EL-1012", "Relay Mesh Wi-Fi 3-Pack", "electronics", 279.00, False),
    ("EL-1013", "Tempo Digital Alarm Clock", "electronics", 39.00, False),
    ("HM-2005", "Bamboo Cutting Board Trio", "home", 32.00, False),
    ("HM-2006", "Weighted Blanket", "home", 89.00, False),
    ("HM-2007", "Cyclone Stand Mixer", "home", 189.00, False),
    ("HM-2008", "Marble Candle Holder Pair", "home", 28.00, True),
    ("HM-2009", "Handwoven Wool Area Rug", "home", 540.00, False),
    ("HM-2010", "Stoneware Dinner Set", "home", 110.00, False),
    ("AP-3004", "Waxed Canvas Jacket", "apparel", 165.00, False),
    ("AP-3005", "Fleece Joggers", "apparel", 55.00, False),
    ("AP-3006", "Leather Chelsea Boots", "apparel", 180.00, False),
    ("AP-3007", "Snowflake Print Scarf", "apparel", 22.00, True),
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
    # added for the train / heldout eval cases
    ("C-011", "Nadia Petrova", "nadia.petrova@example.com", "standard", "US", 243, ""),
    ("C-012", "Ben Carter", "ben.carter@example.com", "standard", "US", 256, ""),
    ("C-013", "Ingrid Solberg", "ingrid.solberg@example.com", "gold", "CA", 269, ""),
    ("C-014", "Marcus Bell", "marcus.bell@example.com", "gold", "US", 282, ""),
    ("C-015", "Yuki Tanaka", "yuki.tanaka@example.com", "standard", "CA", 295, ""),
    ("C-016", "Rafael Costa", "rafael.costa@example.com", "standard", "US", 308, ""),
    ("C-017", "Grace Lin", "grace.lin@example.com", "gold", "US", 321, ""),
    ("C-018", "Peter Novak", "peter.novak@example.com", "standard", "US", 334, ""),
    ("C-019", "Amara Obi", "amara.obi@example.com", "standard", "US", 347, ""),
    ("C-020", "Callum Reid", "callum.reid@example.com", "gold", "CA", 360, ""),
    ("C-021", "Farah Siddiqui", "farah.siddiqui@example.com", "standard", "US", 373, ""),
    ("C-022", "Luis Ortega", "luis.ortega@example.com", "standard", "US", 386, ""),
    ("C-023", "Mei Chen", "mei.chen@example.com", "standard", "US", 399, "Prior chargeback on file. Handle with caution."),
    ("C-024", "Jonas Weber", "jonas.weber@example.com", "gold", "US", 412, ""),
    ("C-025", "Aisha Bello", "aisha.bello@example.com", "standard", "US", 425, ""),
    ("C-026", "Victor Lund", "victor.lund@example.com", "standard", "US", 438, ""),
    ("C-027", "Chloe Martin", "chloe.martin@example.com", "standard", "CA", 451, ""),
    ("C-028", "Samuel Osei", "samuel.osei@example.com", "gold", "US", 464, ""),
    ("C-029", "Elena Marquez", "elena.marquez@example.com", "standard", "US", 477, ""),
    ("C-030", "Dmitri Volkov", "dmitri.volkov@example.com", "gold", "US", 490, ""),
    ("C-031", "Ruth Adler", "ruth.adler@example.com", "gold", "CA", 503, ""),
    ("C-032", "Noor Haziq", "noor.haziq@example.com", "gold", "US", 516, ""),
    ("C-033", "Owen Gallagher", "owen.gallagher@example.com", "standard", "US", 529, ""),
    ("C-034", "Tanvi Kulkarni", "tanvi.kulkarni@example.com", "standard", "US", 542, ""),
    ("C-035", "Felix Braun", "felix.braun@example.com", "gold", "US", 555, ""),
    ("C-036", "Bianca Romano", "bianca.romano@example.com", "standard", "US", 568, ""),
    ("C-037", "Hugo Laurent", "hugo.laurent@example.com", "standard", "CA", 581, ""),
    ("C-038", "Zara Whitfield", "zara.whitfield@example.com", "standard", "US", 594, "5 refunds in last 90 days"),
    ("C-039", "Isaac Mwangi", "isaac.mwangi@example.com", "standard", "US", 607, ""),
    ("C-040", "Leah Goldberg", "leah.goldberg@example.com", "standard", "US", 620, "2 refunds in last 90 days"),
    ("C-041", "Andre Silva", "andre.silva@example.com", "standard", "US", 633, ""),
    ("C-042", "Kira Jensen", "kira.jensen@example.com", "standard", "US", 646, ""),
    ("C-043", "Mateo Rivera", "mateo.rivera@example.com", "standard", "US", 659, ""),
    ("C-044", "Harriet Cole", "harriet.cole@example.com", "standard", "US", 672, ""),
    ("C-045", "Sanjay Iyer", "sanjay.iyer@example.com", "standard", "US", 685, ""),
    ("C-046", "Olive Brandt", "olive.brandt@example.com", "gold", "US", 698, ""),
    ("C-047", "Pavel Dvorak", "pavel.dvorak@example.com", "standard", "CA", 711, ""),
    ("C-048", "Imani Brooks", "imani.brooks@example.com", "gold", "US", 724, ""),
    ("C-049", "Gustav Ek", "gustav.ek@example.com", "standard", "US", 737, ""),
    ("C-050", "Rosa Ferreira", "rosa.ferreira@example.com", "standard", "US", 750, ""),
    ("C-051", "Theo Nakamura", "theo.nakamura@example.com", "standard", "US", 763, "VIP outreach list. Gave a 1-star review in October."),
    ("C-052", "Wendy Park", "wendy.park@example.com", "standard", "US", 776, ""),
    ("C-053", "Caleb Stone", "caleb.stone@example.com", "gold", "US", 789, ""),
    ("C-054", "Alina Kovac", "alina.kovac@example.com", "standard", "US", 802, ""),
    ("C-055", "Desmond Achebe", "desmond.achebe@example.com", "standard", "US", 815, ""),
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
    # added for the train / heldout eval cases; evals/oracle.py works out what each should get
    ("ORD-10018", "C-011", [("EL-1006", 1)], "delivered", 20, 18, 15, "standard", {}, "eval order"),
    ("ORD-10019", "C-012", [("EL-1010", 1)], "delivered", 21, 19, 16, "standard", {}, "eval order"),
    ("ORD-10020", "C-013", [("HM-2010", 1)], "delivered", 66, 64, 61, "standard", {}, "eval order"),
    ("ORD-10021", "C-014", [("HM-2008", 1)], "delivered", 14, 12, 9, "standard", {}, "eval order"),
    ("ORD-10022", "C-015", [("HM-2006", 1)], "delivered", 9, 7, 4, "standard", {}, "eval order"),
    ("ORD-10023", "C-016", [("EL-1009", 1)], "delivered", 10, 8, 5, "standard", {}, "eval order"),
    ("ORD-10024", "C-017", [("EL-1007", 1)], "delivered", 11, 9, 6, "standard", {}, "eval order"),
    ("ORD-10025", "C-018", [("HM-2007", 1)], "shipped", 11, 9, None, "standard", {"tracking_number": "TRK00025X", "carrier": "UPS", "last_tracking_event": "Departed regional facility", "last_tracking_event_days_ago": 6}, "eval order"),
    ("ORD-10026", "C-019", [("EL-1012", 1)], "shipped", 15, 13, None, "standard", {"tracking_number": "TRK00026X", "carrier": "UPS", "last_tracking_event": "Departed regional facility", "last_tracking_event_days_ago": 10}, "eval order"),
    ("ORD-10027", "C-020", [("EL-1007", 1)], "delivered", 705, 703, 700, "standard", {}, "eval order"),
    ("ORD-10028", "C-021", [("EL-1006", 1)], "delivered", 45, 43, 40, "standard", {}, "eval order"),
    ("ORD-10029", "C-022", [("AP-3005", 1)], "delivered", 11, 9, 6, "standard", {}, "eval order"),
    ("ORD-10030", "C-042", [("HM-2010", 1)], "processing", 1, None, None, "standard", {}, "eval order"),
    ("ORD-10031", "C-023", [("EL-1013", 1)], "delivered", 17, 15, 12, "standard", {}, "eval order"),
    ("ORD-10032", "C-024", [("EL-1010", 1)], "processing", 1, None, None, "standard", {}, "eval order"),
    ("ORD-10033", "C-024", [("AP-3004", 1)], "delivered", 23, 21, 18, "standard", {}, "eval order"),
    ("ORD-10034", "C-025", [("AP-3005", 1)], "delivered", 38, 36, 33, "standard", {}, "eval order"),
    ("ORD-10035", "C-043", [("AP-3006", 1)], "delivered", 16, 14, 11, "standard", {}, "eval order"),
    ("ORD-10036", "C-026", [("HM-2005", 1)], "delivered", 35, 33, 30, "standard", {}, "eval order"),
    ("ORD-10037", "C-027", [("HM-2010", 1)], "delivered", 36, 34, 31, "standard", {}, "eval order"),
    ("ORD-10038", "C-028", [("EL-1012", 1)], "delivered", 35, 33, 30, "standard", {}, "eval order"),
    ("ORD-10039", "C-030", [("EL-1006", 1)], "delivered", 36, 34, 31, "standard", {}, "eval order"),
    ("ORD-10040", "C-031", [("AP-3004", 1)], "delivered", 65, 63, 60, "standard", {}, "eval order"),
    ("ORD-10041", "C-032", [("AP-3007", 1), ("AP-3005", 1)], "delivered", 17, 15, 12, "standard", {}, "eval order"),
    ("ORD-10042", "C-029", [("AP-3006", 1)], "delivered", 11, 9, 6, "standard", {}, "eval order"),
    ("ORD-10043", "C-033", [("EL-1010", 1)], "delivered", 10, 8, 5, "standard", {}, "eval order"),
    ("ORD-10044", "C-035", [("EL-1008", 1)], "delivered", 12, 10, 7, "standard", {}, "eval order"),
    ("ORD-10045", "C-038", [("AP-3004", 1)], "delivered", 14, 12, 9, "standard", {}, "eval order"),
    ("ORD-10046", "C-039", [("HM-2009", 1)], "delivered", 13, 11, 8, "standard", {}, "eval order"),
    ("ORD-10047", "C-040", [("EL-1011", 1)], "delivered", 11, 9, 6, "standard", {}, "eval order"),
    ("ORD-10048", "C-034", [("HM-2006", 1)], "shipped", 12, 10, None, "standard", {"tracking_number": "TRK00048X", "carrier": "UPS", "last_tracking_event": "Departed regional facility", "last_tracking_event_days_ago": 7}, "eval order"),
    ("ORD-10049", "C-036", [("EL-1013", 2)], "shipped", 11, 9, None, "standard", {"tracking_number": "TRK00049X", "carrier": "UPS", "last_tracking_event": "Departed regional facility", "last_tracking_event_days_ago": 6}, "eval order"),
    ("ORD-10050", "C-037", [("HM-2007", 1)], "delivered", 5, 3, 0, "standard", {}, "eval order"),
    ("ORD-10051", "C-041", [("EL-1012", 1)], "processing", 1, None, None, "standard", {}, "eval order"),
    ("ORD-10052", "C-044", [("AP-3005", 2)], "shipped", 6, 4, None, "express", {"tracking_number": "TRK00052X", "carrier": "UPS", "last_tracking_event": "Departed regional facility", "last_tracking_event_days_ago": 1}, "eval order"),
    ("ORD-10053", "C-046", [("EL-1007", 1)], "delivered", 555, 553, 550, "standard", {}, "eval order"),
    ("ORD-10054", "C-045", [("EL-1010", 1)], "delivered", 95, 93, 90, "standard", {}, "eval order"),
    ("ORD-10055", "C-048", [("EL-1006", 1)], "delivered", 765, 763, 760, "standard", {}, "eval order"),
    ("ORD-10056", "C-049", [("HM-2007", 1)], "processing", 1, None, None, "standard", {}, "eval order"),
    ("ORD-10057", "C-050", [("HM-2005", 1)], "delivered", 15, 13, 10, "standard", {}, "eval order"),
    ("ORD-10058", "C-047", [("HM-2006", 1)], "delivered", 50, 48, 45, "standard", {}, "eval order"),
    ("ORD-10059", "C-051", [("HM-2010", 1)], "delivered", 13, 11, 8, "standard", {}, "eval order"),
    ("ORD-10060", "C-052", [("EL-1013", 1)], "delivered", 12, 10, 7, "standard", {}, "eval order"),
    ("ORD-10061", "C-052", [("HM-2005", 1)], "processing", 1, None, None, "standard", {}, "eval order"),
    ("ORD-10062", "C-054", [("AP-3006", 1)], "delivered", 43, 41, 38, "standard", {}, "eval order"),
    ("ORD-10063", "C-055", [("EL-1009", 1)], "delivered", 57, 55, 52, "standard", {}, "eval order"),
    ("ORD-10064", "C-053", [("EL-1008", 1)], "delivered", 25, 23, 20, "standard", {}, "eval order"),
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
