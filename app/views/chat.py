"""Section 2: talk to the agent live on Groq, and see every tool call and the harness it ran with."""

import json

import streamlit as st

from common import explain, harness_choices, has_key
from agent.agent import SupportSession
from agent.harness import load_harness

st.title("💬 Talk to the agent")
explain("You play the customer. The agent runs on your free Groq key with the harness you pick. "
        "Under each reply you can open <b>what it did</b>: every tool call, its input and the data that came back. "
        "On the right is the <b>action log</b> (what the store recorded) — that's what the evals score.")

choices = harness_choices()
c1, c2 = st.columns([3, 1])
label = c1.selectbox("Harness version to chat with", list(choices), help="Pick an older version to feel the difference the loop made.")
if c2.button("🧹 New conversation", width="stretch"):
    st.session_state.pop("chat", None)

folder = choices[label]
if "chat" not in st.session_state or st.session_state["chat"]["folder"] != str(folder):
    st.session_state["chat"] = {"folder": str(folder), "session": None, "turns": []}
chat = st.session_state["chat"]
harness = load_harness(folder)

left, right = st.columns([2.2, 1])

with right:
    st.markdown(f"**Harness:** `{harness.name}`  \n**Model:** `{harness.config['model']}` · effort `{harness.config.get('reasoning_effort')}`")
    s = chat["session"]
    st.markdown("#### 🧾 Action log")
    if s and s.actions:
        for a in s.actions:
            st.success(f"**{a['type']}** · {a['reference']}\n\n```json\n{json.dumps({k: v for k, v in a.items() if k not in ('type', 'reference')}, indent=1)}\n```")
    else:
        st.caption("Nothing done yet. Returns, cancellations, claims and escalations appear here.")
    if s:
        st.caption(f"Tokens so far: {s.usage['input_tokens']:,} in · {s.usage['output_tokens']:,} out · {s.usage['runs']} turns")
    with st.expander("👀 What the model is told (system prompt)"):
        st.code(harness.render_system(), language="markdown")
    st.markdown("#### Try saying")
    examples = [
        "I'm lena.okafor@example.com, return both items on ORD-10005",
        "sofia.rossi@example.com, my webcam from ORD-10013 died",
        "diego.alvarez@example.com, refund ORD-10011",
        "Hi, maya.fernandes@example.com. Where is my order ORD-10003?",
    ]
    for ex in examples:
        if st.button(ex, width="stretch"):
            st.session_state["pending"] = ex
    st.caption("Each hides a policy trap: a final-sale item, Gold's 2-year warranty, a refund that must be escalated.")

with left:
    for turn in chat["turns"]:
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant"):
            st.write(turn["reply"])
            if turn["tools"]:
                with st.expander(f"🔧 {len(turn['tools'])} tool call{'s' if len(turn['tools']) != 1 else ''} · {turn['seconds']}s"):
                    for i, t in enumerate(turn["tools"], 1):
                        st.markdown(f"**{i}. `{t['name']}`**{' ⚠️ error' if t['is_error'] else ''}")
                        a, b = st.columns(2)
                        a.caption("input")
                        a.code(json.dumps(t["input"], indent=1), language="json")
                        b.caption("output")
                        b.code((t["output"] or "")[:1500], language="json")

    if not has_key():
        st.warning("Add your Groq key in the sidebar to chat. It stays in this browser session only.")
    prompt = st.chat_input("Write as the customer…", disabled=not has_key())
    prompt = prompt or st.session_state.pop("pending", None)
    if prompt and has_key():
        if chat["session"] is None:
            chat["session"] = SupportSession(harness)
        sess = chat["session"]
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking and calling tools… (free tier may pause to respect rate limits)"):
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
