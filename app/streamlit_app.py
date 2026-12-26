"""Harness² Lab: see how the support agent is built, talk to it, watch it improve itself, read its evals.

    cd support-agent
    pip install -r requirements.txt
    streamlit run app/streamlit_app.py
"""

import importlib
import os
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Streamlit re-runs page files on every interaction but keeps imported modules from outside app/
# (agent/, evals/, loop/) in memory. After a git push to the hosted app, reload the ones whose file
# changed, in dependency order, so new code takes effect without a manual reboot.
PROJECT_MODULES = ["agent.harness", "agent.backend", "agent.agent", "evals.stats", "evals.run_evals",
                   "loop.versions", "loop.proposer", "loop.outer_loop"]


@st.cache_resource
def _loaded_at() -> dict:
    return {"_start": time.time()}


def reload_changed_modules():
    seen = _loaded_at()
    for name in PROJECT_MODULES:
        mod = sys.modules.get(name)
        f = getattr(mod, "__file__", None)
        if not f or not os.path.exists(f):
            continue
        if os.path.getmtime(f) > seen.get(name, seen["_start"]):
            try:
                importlib.reload(mod)
            except Exception:
                # A half-deployed push can fail to import for a moment; drop the module so the
                # next import loads it fresh instead of keeping a stale or broken copy.
                sys.modules.pop(name, None)
            seen[name] = time.time()


# This must run BEFORE importing anything from app/ (common, persist, views): Streamlit re-imports a
# changed app/ module itself, and if that module needs a new name from evals/ or loop/, the stale copy
# in memory would raise ImportError and take the whole app down.
reload_changed_modules()

import persist  # noqa: E402
from common import groq_key_sidebar  # noqa: E402

st.set_page_config(page_title="Kestrel Goods · Harness² Lab", page_icon="🪶", layout="wide")

# Older versions of this app put a visitor's Groq key in os.environ, which every session on a hosted
# server shares. Keys now live only in each visitor's session, so clear any leftover from the process.
os.environ.pop("GROQ_API_KEY", None)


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
    "Start here": [
        st.Page(views / "home.py", title="Welcome to Kestrel Goods", icon="🏠", default=True),
    ],
    "Guided tour": [
        st.Page(views / "chat.py", title="1 · Help Center (chat with Kit)", icon="💬"),
        st.Page(views / "architecture.py", title="2 · How Kit works", icon="🏗️"),
        st.Page(views / "evals.py", title="3 · Kit's report card", icon="📊"),
        st.Page(views / "self_improve.py", title="4 · Watch Kit improve itself", icon="🔁"),
    ],
})
nav.run()
groq_key_sidebar()   # after the page, so tour progress counts the page you're on
