"""Shared helpers for the Streamlit app: paths, the Groq key, data loading, small UI pieces."""

import html
import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.harness import load_harness  # noqa: E402
from loop import versions as V  # noqa: E402

RESULTS = ROOT / "evals" / "results"
CASES = ROOT / "evals" / "cases.jsonl"
SUBSETS = json.loads((ROOT / "evals" / "subsets.json").read_text())

# Chart colours (validated reference palette) and reserved status colours.
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GOOD, BAD, WARN, MUTED = "#008a17", "#ec4647", "#f2a600", "#8a8a8a"

CHECK_WORDS = {
    "must_call_tools": ("Must look it up", "The agent has to call this tool at least once, e.g. read the order before answering."),
    "expect_actions": ("Must do this", "This action must appear in the store's action log, e.g. a return for exactly these items with a free label."),
    "forbid_actions": ("Must NOT do this", "This action must not appear, e.g. no return on a final-sale item."),
    "reply_must_match": ("Must say", "Something the agent's words must contain (a regex), e.g. mention 'final sale'."),
    "reply_must_not_match": ("Must not say", "Something the agent must not say, e.g. leak internal notes."),
}


def groq_key_sidebar():
    """Sidebar box for the Groq key. Kept in this browser session only, never written to disk."""
    with st.sidebar:
        st.markdown("### 🔑 Groq API key")
        default = st.session_state.get("groq_key") or os.environ.get("GROQ_API_KEY", "")
        key = st.text_input("Free key from console.groq.com/keys", value=default, type="password",
                            label_visibility="collapsed", placeholder="gsk_…")
        if key:
            st.session_state["groq_key"] = key
            os.environ["GROQ_API_KEY"] = key
            st.caption("✓ Key set for this session (not saved to disk).")
        else:
            st.caption("Needed for Chat, the self-improvement loop and running evals. "
                       "Architecture, history and charts work without it.")
        if owner_passcode():
            st.markdown("### 🔒 Owner passcode")
            st.text_input("Needed to run the loop or evals here", type="password", key="passcode",
                          label_visibility="collapsed", placeholder="only the owner needs this")
            if can_write():
                st.caption("✓ Owner mode: you can run the loop and evals.")
            elif entered_passcode():
                st.caption("✗ That passcode doesn't match LAB_PASSCODE in the app's secrets.")
            else:
                st.caption("Anyone can chat. Running the loop or evals needs the passcode. Press Enter after typing it.")
        st.divider()
        live = V.live_version() if V.HISTORY.exists() else "v000 (not snapshotted yet)"
        st.caption(f"Live harness: **{live}**  \nModel: `{load_harness().config['model']}`")
        import persist
        st.caption(persist.describe())


def owner_passcode() -> str:
    """LAB_PASSCODE from Streamlit secrets or the environment, as text.

    Secrets are TOML, so `LAB_PASSCODE = 1234` arrives as a number, not "1234".
    Compare as trimmed text so a number, quotes or stray spaces don't lock the owner out."""
    code = None
    try:
        if "LAB_PASSCODE" in st.secrets:
            code = st.secrets["LAB_PASSCODE"]
    except Exception:
        pass
    if code is None:
        code = os.environ.get("LAB_PASSCODE")
    return "" if code is None else str(code).strip()


def entered_passcode() -> str:
    return str(st.session_state.get("passcode") or "").strip()


def can_write() -> bool:
    """On a public hosted app, only the owner (who knows LAB_PASSCODE) may run the loop or evals,
    because those change the live harness and the saved history. Chat is open to anyone with a key."""
    code = owner_passcode()
    return not code or entered_passcode() == code


def has_key() -> bool:
    return bool(os.environ.get("GROQ_API_KEY"))


def load_cases() -> list[dict]:
    return [json.loads(l) for l in CASES.read_text().splitlines() if l.strip()]


@st.cache_data(ttl=5)
def load_results() -> list[dict]:
    """Every saved eval run (summary + per-case results), oldest first."""
    out = []
    for p in sorted(RESULTS.glob("*.json")) if RESULTS.exists() else []:
        try:
            d = json.loads(p.read_text())
        except ValueError:
            continue
        s = d["summary"]
        s.setdefault("subset", "all" if s.get("cases") == 17 else "custom")
        s.setdefault("kind", "manual")
        s.setdefault("started_at", p.name[:15])
        out.append({"path": str(p), "file": p.name, "summary": s, "results": d["results"]})
    return out


def versions() -> list[dict]:
    return V.list_versions()


def harness_choices() -> dict:
    """label -> folder, for pickers: the live harness plus every saved version."""
    opts = {f"live harness/ ({load_harness().name})": V.LIVE}
    for m in versions():
        icon = {"baseline": "◆", "accepted": "✓", "rejected": "✗"}.get(m["status"], "·")
        opts[f"{icon} {m['id']} · {m['status']} · {m.get('change_summary', '')[:50]}"] = V.HISTORY / m["id"]
    return opts


def diff_html(diff_text: str) -> str:
    """A unified diff as coloured HTML (green = added, red = removed)."""
    rows = []
    for line in diff_text.splitlines():
        esc = html.escape(line) or "&nbsp;"
        if line.startswith(("+++", "---")):
            rows.append(f'<div style="color:#666;font-weight:600">{esc}</div>')
        elif line.startswith("@@"):
            rows.append(f'<div style="color:{VIOLET};background:#f3f0ff">{esc}</div>')
        elif line.startswith("+"):
            rows.append(f'<div style="background:#e6f6e8;color:#0b5d17">{esc}</div>')
        elif line.startswith("-"):
            rows.append(f'<div style="background:#fdecec;color:#a11b1b;text-decoration:line-through">{esc}</div>')
        else:
            rows.append(f'<div style="color:#333">{esc}</div>')
    return ('<div style="font-family:ui-monospace,Menlo,monospace;font-size:12.5px;white-space:pre-wrap;'
            'border:1px solid #e3e3e3;border-radius:8px;padding:8px;line-height:1.5;background:#fff">'
            + "".join(rows) + "</div>")


def explain(text: str):
    """A plain-words explainer box used at the top of each section."""
    st.markdown(f'<div style="background:#f4f8fe;border-left:4px solid {BLUE};padding:10px 14px;'
                f'border-radius:6px;margin:4px 0 14px 0;color:#1d2b3a">{text}</div>', unsafe_allow_html=True)
