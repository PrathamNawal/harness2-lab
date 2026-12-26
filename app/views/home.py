"""Start here: what this store is, who Kit is, what Harness² means, what you need, and where to go."""

import streamlit as st

from common import has_key, load_cases, load_results, owner_passcode, model_of, pass_rate
from ui import TOUR, badge, product_emoji, products, store_header

store_header("Welcome")
st.markdown('<div class="kg-promo">🎁 Gold members get longer return windows, free return labels and a 2-year electronics warranty</div>',
            unsafe_allow_html=True)

hero_l, hero_r = st.columns([1.5, 1])
with hero_l:
    st.markdown("## Meet **Kit**, the AI support agent that teaches itself to do its job better")
    st.markdown(
        "**Kestrel Goods** is a pretend online store selling electronics, home goods and apparel in the US and Canada. "
        "Its customers write to the Help Center about returns, refunds, late parcels, cancellations and broken gadgets. "
        "**Kit** answers them: it looks up the customer and the order, reads the store policy, and then acts — "
        "creates a return, cancels an order, opens a warranty claim, or hands off to a human.")
    st.markdown(
        "The twist: Kit's **model never changes**. What changes is its **playbook** — the instructions, tool descriptions "
        "and lessons it's given. A second AI reads where Kit fails, rewrites the playbook, re-tests it, and keeps the "
        "change only if Kit scores better. That idea is called **Harness²** (from Google Research): improve an agent "
        "by improving its *harness*, not by retraining the model.")
with hero_r:
    st.markdown(f"""
<div style="border:1.5px solid #cfdcf3;background:#f7faff;border-radius:14px;padding:14px 16px">
<div style="font-size:34px">🤖</div><b style="font-size:17px">Kit · Kestrel support agent</b>
<div style="color:#556;font-size:13px;margin:4px 0 8px">Runs on Groq <code>openai/gpt-oss-120b</code></div>
<div style="font-size:13.5px;line-height:1.7">
🔎 Looks up customers and orders<br>📜 Reads the store's 5 policies<br>↩️ Creates returns (with or without a free label)<br>
✋ Cancels orders that haven't shipped<br>📦 Opens lost-parcel investigations<br>🛠️ Opens warranty claims<br>🙋 Escalates to a human when policy says so
</div></div>""", unsafe_allow_html=True)

st.markdown("### 🛍️ What the store sells")
st.caption("These are the products Kit's customers have bought. **Final sale** items can never be returned — one of the traps Kit has to get right.")
prods = products()
for row in range(0, len(prods), 6):
    cols = st.columns(6)
    for col, p in zip(cols, prods[row:row + 6]):
        tag = badge("Final sale", "#a11b1b", "#fdecec") if p["final_sale"] else badge(p["category"].title(), "#14213d", "#eef1f6")
        col.markdown(f'<div class="kg-card"><div class="em">{product_emoji(p["name"], p["category"])}</div>'
                     f'<b>{p["name"]}</b><span class="kg-price">${p["price"]:.2f}</span><br>{tag}</div>', unsafe_allow_html=True)

st.markdown("### 🧭 How this lab works, in 3 steps")
a, b, c = st.columns(3)
for col, (em, title, text) in zip((a, b, c), [
    ("💬", "1 · A customer asks", "You play a real customer from the store's records and ask Kit for help. You see every lookup and action Kit takes."),
    ("📊", "2 · Kit gets a report card", f"{len(load_cases())} scripted customers with known right answers grade Kit. Did it refund when it should have escalated? It shows up here."),
    ("🔁", "3 · Kit rewrites its playbook", "An AI coach reads the failures, suggests edits to Kit's playbook and keeps one only if Kit does better. Then the result is checked on customers the coach never saw."),
]):
    col.markdown(f'<div class="kg-card" style="padding:14px"><div class="em">{em}</div><b>{title}</b>'
                 f'<span style="font-size:13.5px;color:#333">{text}</span></div>', unsafe_allow_html=True)

st.markdown("### ✅ Before you start")
s1, s2 = st.columns(2)
with s1:
    if has_key():
        st.success("**Groq API key: set.** You can chat with Kit.")
    else:
        st.info("**1 · Get a free Groq API key (1 minute).** Kit runs on Groq's free tier.\n\n"
                "Go to [console.groq.com/keys](https://console.groq.com/keys) → sign in → **Create API Key** → copy it → "
                "paste it in the **Setup** box in the left sidebar and press Enter. It stays in this browser tab only.\n\n"
                "No key? You can still browse every page, replays and charts.")
with s2:
    if owner_passcode():
        st.info("**2 · Owner passcode: visitors can skip this.** It only unlocks the two buttons that change Kit's shared "
                "playbook for everyone: *Run report card* and *Start self-improvement*. Visitors can still replay past runs.")
    else:
        st.info("**2 · No passcode needed** on this copy: every button is open.")

st.markdown("### 🚶 Your guided tour")
st.caption("Four stops, about 10 minutes. Each page ends with a **Next** button, and the step bar at the top shows where you are.")
seen = st.session_state.get("visited", set())
cols = st.columns(4)
for i, (col, s) in enumerate(zip(cols, TOUR), 1):
    with col:
        done = " ✓" if s["page"] in seen else ""
        st.markdown(f'<div class="kg-card" style="padding:14px;border-color:#9ec3f0"><div class="em">{s["icon"]}</div>'
                    f'<b>Step {i} · {s["title"]}{done}</b><span style="font-size:13.5px">{s["goal"]}</span></div>', unsafe_allow_html=True)
        st.page_link(s["page"], label=f"Open step {i}", icon="➡️")

runs = load_results()
if runs:
    last = runs[-1]["summary"]
    st.caption(f"Latest report card: playbook **{last['harness']}** passed {pass_rate(runs[-1]['results']):.0%} of "
               f"the *{last['subset']}* set (model `{model_of(last)}`).")

st.divider()
st.markdown("#### ➡️ Start with Step 1 · Help Center")
st.caption("Pick a customer, pick one of their orders, click a suggested question. Takes 30 seconds.")
st.page_link(TOUR[0]["page"], label="Go to the Help Center", icon="💬")
