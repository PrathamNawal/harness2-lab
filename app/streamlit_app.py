"""Harness² Lab: see how the support agent is built, talk to it, watch it improve itself, read its evals.

    cd support-agent
    pip install -r requirements.txt
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import persist  # noqa: E402
from common import groq_key_sidebar  # noqa: E402

st.set_page_config(page_title="Harness² Lab", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Loading the lab's history from GitHub…")
def restore_history():
    """Once per server start: bring back saved versions, runs and results (hosted app only)."""
    try:
        return persist.pull()
    except Exception as e:
        return f"Couldn't load history from GitHub: {e}"


restored = restore_history()

views = Path(__file__).resolve().parent / "views"
nav = st.navigation({
    "Harness² Lab": [
        st.Page(views / "architecture.py", title="1 · How it's built", icon="🏗️", default=True),
        st.Page(views / "chat.py", title="2 · Talk to the agent", icon="💬"),
        st.Page(views / "self_improve.py", title="3 · Watch it improve itself", icon="🔁"),
        st.Page(views / "evals.py", title="4 · Understand the evals", icon="📊"),
    ]
})
groq_key_sidebar()
nav.run()
