"""Step 1 · Help Center: play a customer, pick an order, ask Kit. Every lookup and action is shown."""

import json

import streamlit as st

from common import agent_model_factory, harness_choices, has_key
from agent.agent import SupportSession
from agent.harness import load_harness
from ui import STATUS, badge, customers, next_step, orders, product_emoji, step_bar, store_header, suggested_questions

PAGE = "views/chat.py"
store_header("Help Center")
step_bar(PAGE)
st.markdown("### 💬 Ask Kit for help, as one of the store's customers")
st.caption("**How to use this page:** ① pick who you are, ② pick one of your orders, ③ click a suggested question "
           "(or type your own), ④ open *What Kit did* under the reply to see its lookups and actions.")

if not has_key():
    st.warning("**Kit needs a Groq API key to answer.** Paste your free key in the **Setup** box in the left sidebar "
               "([get one here](https://console.groq.com/keys), 1 minute). You can explore customers and orders meanwhile.")

# ---------- ① who are you ----------
custs = customers()
by_id = {c["customer_id"]: c for c in custs}
all_orders = orders()
label = {c["customer_id"]: f"{c['name']} · {'⭐ Gold' if c['membership_tier'] == 'gold' else 'Standard'} · {c['country']}" for c in custs}
top_l, top_r = st.columns([1.2, 1])
with top_l:
    cid = st.selectbox("① Who are you?", list(label), format_func=label.get, key="cust",
                       help="Each customer is set up for different situations. Switching starts a new conversation.")
cust = by_id[cid]
with top_r:
    tier = badge("⭐ Gold member", "#7a4b00", "#fff4e5") if cust["membership_tier"] == "gold" else badge("Standard member", "#14213d", "#eef1f6")
    st.markdown(f'<div class="kg-card"><b>{cust["name"]}</b>{tier}<br><span style="font-size:13px;color:#556">'
                f'{cust["email"]} · customer since {cust["member_since"]} · {cust["country"]}</span></div>', unsafe_allow_html=True)

with st.expander("⚙️ Advanced: which playbook version should Kit use?"):
    choices = harness_choices()
    hv = st.selectbox("Playbook (harness) version", list(choices),
                      help="The live one is the best so far. Pick an older version to feel what the self-improvement loop changed.")
folder = choices[hv]

state_key = f"{cid}|{folder}"
if st.session_state.get("chat", {}).get("key") != state_key:
    st.session_state["chat"] = {"key": state_key, "session": None, "turns": []}
chat = st.session_state["chat"]
harness = load_harness(folder)

left, right = st.columns([1, 1.45])

# ---------- ② your orders ----------
with left:
    my = [o for o in all_orders if o["customer_id"] == cid]
    st.markdown(f"**② Your orders ({len(my)})** — click a button to send that question (hover to read it)")
    for o in my:
        name, fg, bg = STATUS.get(o["status"], (o["status"], "#333", "#eee"))
        items = "".join(f'<div style="font-size:13px">{product_emoji(i["name"], i["category"])} {i["name"]} · ${i["unit_price"]:.2f}'
                        + (" " + badge("Final sale", "#a11b1b", "#fdecec") if i["final_sale"] else "") + "</div>" for i in o["items"])
        dates = " · ".join(f"{k.replace('_at', '')} {o[k]}" for k in ("ordered_at", "delivered_at") if o.get(k))
        st.markdown(f'<div class="kg-card" style="margin-top:8px"><b>{o["order_id"]}</b> {badge(name, fg, bg)}'
                    f'<span style="font-size:12px;color:#667">{dates} · total ${o["total"]:.2f}</span>{items}</div>', unsafe_allow_html=True)
        for qi, (lab, q) in enumerate(suggested_questions(o, cust)):
            if st.button(lab, key=f"q-{o['order_id']}-{qi}", width="stretch", disabled=not has_key(),
                         help=f"Sends: “{q}”"):
                st.session_state["pending"] = q
        with st.expander("🤫 What should Kit do? (spoiler)"):
            st.caption(o["scenario"] + ". Store date is 2026-12-03; Kit should work this out from the policy and the dates.")
    st.caption("Kit doesn't see these spoilers. It must find the customer, read the order and the policy itself.")

# ---------- ③ the conversation ----------
with right:
    st.markdown(f"**③ Conversation with Kit** · playbook `{harness.name}`")
    if not chat["turns"]:
        st.info(f"👋 Hi {cust['name'].split()[0]}! Click a question on the left, or type below. "
                "Tip: include your email and order number, like a real support request.")
    for turn in chat["turns"]:
        with st.chat_message("user", avatar="🧑"):
            st.write(turn["user"])
        with st.chat_message("assistant", avatar="🤖"):
            st.write(turn["reply"])
            if turn["tools"]:
                with st.expander(f"🔍 What Kit did: {len(turn['tools'])} step{'s' if len(turn['tools']) != 1 else ''} · {turn['seconds']}s"):
                    for i, t in enumerate(turn["tools"], 1):
                        st.markdown(f"**{i}. `{t['name']}`**{' ⚠️ error' if t['is_error'] else ''}")
                        a, b = st.columns(2)
                        a.caption("Kit sent")
                        a.code(json.dumps(t["input"], indent=1), language="json")
                        b.caption("The store answered")
                        b.code((t["output"] or "")[:1500], language="json")
    if chat["turns"]:
        st.caption("Quick replies:")
        qc = st.columns(3)
        for col, q in zip(qc, ["Yes please, go ahead.", "Why is that?", "Can I talk to a human?"]):
            if col.button(q, key=f"qr-{q}", width="stretch", disabled=not has_key()):
                st.session_state["pending"] = q

    s = chat["session"]
    with st.expander("🧾 Store records: what Kit actually did" + (f" ({len(s.actions)})" if s and s.actions else ""), expanded=bool(s and s.actions)):
        if s and s.actions:
            for a in s.actions:
                st.success(f"**{a['type'].replace('_', ' ')}** · ref {a['reference']}\n\n```json\n"
                           f"{json.dumps({k: v for k, v in a.items() if k not in ('type', 'reference')}, indent=1)}\n```")
        else:
            st.caption("Nothing yet. Returns, cancellations, claims and escalations appear here. "
                       "This record — not Kit's words — is what the Report card grades.")
        if s:
            st.caption(f"Tokens used: {s.usage['input_tokens']:,} in · {s.usage['output_tokens']:,} out")
    with st.expander("📘 Kit's playbook: exactly what it's told"):
        st.code(harness.render_system(), language="markdown")
    if st.button("🧹 Start a new conversation"):
        st.session_state.pop("chat", None)
        st.rerun()

prompt = st.chat_input("Write to Kit as the customer…", disabled=not has_key())
prompt = prompt or st.session_state.pop("pending", None)
if prompt and has_key():
    if chat["session"] is None:
        chat["session"] = SupportSession(harness, model=agent_model_factory()(harness))
    sess = chat["session"]
    with right:
        with st.chat_message("user", avatar="🧑"):
            st.write(prompt)
        with st.spinner("Kit is looking things up… (the free tier sometimes pauses for rate limits)"):
            start = len(sess.trace)
            try:
                reply = sess.send(prompt)
            except Exception as e:
                reply = f"⚠️ {type(e).__name__}: {e}"
    new = sess.trace[start:]
    secs = next((x.get("latency_s") for x in new if x["type"] == "assistant"), "?")
    chat["turns"].append({"user": prompt, "reply": reply, "seconds": secs,
                          "tools": [x for x in new if x["type"] == "tool_call"]})
    st.rerun()

next_step(PAGE, "Now that you've seen Kit work, see the parts that make it tick.")
