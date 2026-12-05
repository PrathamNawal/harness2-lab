"""The guided-tour UI: store look, step bar, "Next" buttons, and the store's data for the Help Center.

Words used across the app, so a newcomer meets one vocabulary:
  Kestrel Goods   the pretend online store
  Kit             its AI support agent
  playbook        Kit's harness: instructions, tool descriptions, memory, settings
  report card     the evals: scripted customers + checks
"""

import json
import re

import streamlit as st

from common import ROOT

HOME = "views/home.py"
TOUR = [
    {"page": "views/chat.py", "title": "Help Center", "icon": "💬",
     "goal": "Play a customer and ask Kit for help with an order."},
    {"page": "views/architecture.py", "title": "How Kit works", "icon": "🏗️",
     "goal": "See the parts behind the chat: the playbook, tools, store and data."},
    {"page": "views/evals.py", "title": "Report card", "icon": "📊",
     "goal": "See how Kit is graded, and which situations it still gets wrong."},
    {"page": "views/self_improve.py", "title": "Self-improvement", "icon": "🔁",
     "goal": "Watch Kit rewrite its own playbook and keep only changes that score better."},
]

CAT_EMOJI = {"electronics": "🎧", "home": "🏠", "apparel": "👕"}
PRODUCT_EMOJI = {"Earbuds": "🎧", "Smartwatch": "⌚", "Webcam": "📷", "Power Bank": "🔋", "Diffuser": "🌿",
                 "Skillet": "🍳", "Coffee": "☕", "Lamp": "💡", "Shoes": "👟", "Runner": "👟", "Beanie": "🧢",
                 "Jacket": "🧥", "Sweater": "🧶", "Throw": "🛋️", "Blanket": "🛋️", "Speaker": "🔊", "Kettle": "🫖"}
STATUS = {"delivered": ("Delivered", "#008a17", "#e6f6e8"), "shipped": ("In transit", "#257de0", "#eaf2fd"),
          "processing": ("Processing", "#8a5a00", "#fdf3dc"), "cancelled": ("Cancelled", "#666", "#eee"),
          "partially_shipped": ("Partly shipped", "#6a4ce2", "#f1edff")}

STORE_CSS = """
<style>
.kg-bar{display:flex;align-items:center;justify-content:space-between;background:#14213d;color:#fff;
        padding:10px 18px;border-radius:12px;margin-bottom:10px}
.kg-logo{font-weight:800;font-size:20px;letter-spacing:-.3px}
.kg-logo span{color:#ffb347}
.kg-nav{font-size:13px;opacity:.85}
.kg-promo{background:#fff4e5;border:1px solid #ffd8a8;color:#7a4b00;border-radius:10px;padding:6px 12px;
          font-size:13px;margin-bottom:12px;text-align:center}
.kg-card{border:1px solid #e6e8ee;border-radius:12px;padding:10px 12px;background:#fff;height:100%}
.kg-card .em{font-size:30px}
.kg-card b{display:block;font-size:14px;margin-top:2px}
.kg-price{font-weight:700;color:#14213d}
.kg-badge{display:inline-block;font-size:11px;font-weight:700;border-radius:8px;padding:1px 7px;margin-right:4px}
.kg-step{display:flex;gap:6px;margin:0 0 14px}
.kg-step div{flex:1;border-radius:9px;padding:6px 8px;font-size:12.5px;border:1.5px solid #e2e2e2;color:#888;background:#fafafa}
.kg-step .on{background:#257de0;color:#fff;border-color:#257de0;font-weight:700}
.kg-step .done{background:#eef5ff;color:#14213d;border-color:#9ec3f0}
</style>
"""


def store_header(subtitle: str = "Help Center"):
    st.markdown(STORE_CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="kg-bar"><div class="kg-logo">🪶 Kestrel <span>Goods</span> · <small style="font-weight:500">{subtitle}</small></div>'
                f'<div class="kg-nav">Electronics · Home · Apparel · Help Center</div></div>', unsafe_allow_html=True)


def badge(text, fg, bg):
    return f'<span class="kg-badge" style="color:{fg};background:{bg}">{text}</span>'


def mark_visited(page: str):
    st.session_state.setdefault("visited", set()).add(page)


def step_bar(current: str):
    """'You are here' strip across the four tour stops."""
    st.markdown(STORE_CSS, unsafe_allow_html=True)
    mark_visited(current)
    seen = st.session_state.get("visited", set())
    cells = []
    for i, s in enumerate(TOUR, 1):
        cls = "on" if s["page"] == current else ("done" if s["page"] in seen else "")
        tick = "✓ " if s["page"] in seen and s["page"] != current else ""
        cells.append(f'<div class="{cls}">{tick}Step {i} · {s["icon"]} {s["title"]}</div>')
    st.markdown('<div class="kg-step">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def next_step(current: str, extra: str = ""):
    """The bottom-of-page 'what next' card, so nobody is left wondering."""
    pages = [s["page"] for s in TOUR]
    i = pages.index(current)
    st.divider()
    if i + 1 < len(TOUR):
        nxt = TOUR[i + 1]
        st.markdown(f"#### ➡️ Next: Step {i + 2} · {nxt['title']}")
        st.caption(nxt["goal"] + (" " + extra if extra else ""))
        st.page_link(nxt["page"], label=f"Go to {nxt['title']}", icon=nxt["icon"])
    else:
        st.markdown("#### 🎉 You've seen the whole loop")
        st.caption("Go back to the Help Center and chat with the newest playbook version to feel the difference, "
                   "or check the Report card's holdout set to confirm the gain is real. " + extra)
        c1, c2 = st.columns(2)
        with c1:
            st.page_link("views/chat.py", label="Chat with the improved Kit", icon="💬")
        with c2:
            st.page_link("views/evals.py", label="Check the Report card", icon="📊")
    if i > 0:
        prev = TOUR[i - 1]
        st.page_link(prev["page"], label=f"Back to {prev['title']}", icon="↩️")


# ---------------- store data ----------------

def _load(name):
    return json.loads((ROOT / "data" / name).read_text())


@st.cache_data
def products():
    return _load("products.json")


@st.cache_data
def customers():
    return _load("customers.json")


@st.cache_data
def orders():
    return _load("orders.json")


@st.cache_data
def eval_prompts() -> dict:
    """order_id -> the real opening line an eval case uses for it (good, tested questions)."""
    out = {}
    for line in (ROOT / "evals" / "cases.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        m = re.search(r"ORD-\d+", c["turns"][0])
        if m:
            out.setdefault(m.group(0), c["turns"][0])
    return out


def product_emoji(name: str, category: str = "") -> str:
    for k, e in PRODUCT_EMOJI.items():
        if k.lower() in name.lower():
            return e
    return CAT_EMOJI.get(category, "📦")


def suggested_questions(order: dict, customer: dict) -> list[tuple[str, str]]:
    """(button label, message) pairs a customer would plausibly send about this order.
    The first is the tested opening line from the report card when this order has one."""
    email, oid = customer["email"], order["order_id"]
    first = order["items"][0]["name"]
    qs = []
    if oid in eval_prompts():
        qs.append(("⭐ The situation this order was made for", eval_prompts()[oid]))
    st_ = order["status"]
    if st_ == "processing":
        qs.append(("✋ Ask to cancel it", f"Hi, I'm {email}. Please cancel order {oid}, I ordered by mistake."))
    elif st_ in ("shipped", "partially_shipped"):
        qs.append(("📦 Ask where it is", f"Hi, {email} here. Where is my order {oid}?"))
    elif st_ == "cancelled":
        qs.append(("💸 Ask about the refund", f"I'm {email}. When will I get my refund for {oid}?"))
    else:
        qs.append((f"↩️ Ask to return the {first}", f"Hi, I'm {email}. Can I return the {first} from {oid}?"))
        if any(i["category"] == "electronics" for i in order["items"]):
            qs.append(("🛠️ Say it stopped working", f"{email} here. The {first} from {oid} stopped working. What can you do?"))
    seen, out = set(), []
    for label, q in qs:
        if q not in seen:
            seen.add(q)
            out.append((label, q))
    return out[:3]
