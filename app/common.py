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
try:
    from evals.run_evals import run_is_usable  # noqa: E402
except ImportError:  # an older evals module still in memory; same rule, defined here
    def run_is_usable(summary: dict) -> bool:
        return not summary.get("errors") and (summary.get("input_tokens", 0) + summary.get("output_tokens", 0)) > 0
from loop import versions as V  # noqa: E402

RESULTS = ROOT / "evals" / "results"
CASES = ROOT / "evals" / "cases.jsonl"
SUBSETS = json.loads((ROOT / "evals" / "subsets.json").read_text())
SET_NAMES = [k for k in SUBSETS if not k.startswith("_")] + ["all"]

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
    """Sidebar 'Setup' checklist: the Groq key (anyone) and the owner passcode (owner only)."""
    with st.sidebar:
        st.markdown("### 🧰 Setup")
        st.markdown(("✅" if has_key() else "1️⃣") + " **Groq API key** — free, lets Kit think")
        st.text_input("Groq API key", type="password", key="groq_key_input",
                      label_visibility="collapsed", placeholder="paste gsk_… and press Enter")
        if has_key():
            st.caption("✓ Used only in this browser tab, for your own chats and runs. Never saved or shared.")
        else:
            st.caption("Needed to chat with Kit. Get one free in a minute at "
                       "[console.groq.com/keys](https://console.groq.com/keys) (sign in, *Create API Key*, copy). "
                       "Without it you can still browse every page, replays and charts.")
        if owner_passcode():
            st.markdown(("✅" if can_write() and entered_passcode() else "🔒") + " **Owner passcode** — owner only")
            st.text_input("Owner passcode", type="password", key="passcode",
                          label_visibility="collapsed", placeholder="only the lab's owner needs this")
            if can_write():
                st.caption("✓ Owner mode: you can run the report card and the self-improvement loop.")
            elif entered_passcode():
                st.caption("✗ That passcode doesn't match LAB_PASSCODE in the app's secrets.")
            else:
                st.caption("Visitors skip this. It only guards the buttons that change Kit's shared playbook.")
        st.divider()
        seen = st.session_state.get("visited", set())
        st.caption(f"Tour progress: **{len(seen)}/4** steps visited")
        live = V.live_version(V.HISTORY) if V.HISTORY.exists() else "v000"
        st.caption(f"Kit's playbook version: **{live}**  \nModel: `{load_harness().config['model']}`")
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


def groq_key() -> str:
    """This visitor's own key. Kept per browser session, never in os.environ: on a hosted app the
    process environment is shared by every visitor, so a key put there would be used by all of them."""
    return str(st.session_state.get("groq_key_input") or "").strip()


def has_key() -> bool:
    return bool(groq_key())


def agent_model_factory():
    """harness -> Kit's model, on this visitor's key. The key is read now, on the script thread,
    so the factory also works if eval code calls it from a worker thread."""
    from agent.agent import build_model
    key = groq_key()
    return lambda harness: build_model(harness, api_key=key)


def proposer_llm():
    """The loop's proposer call, on this visitor's key."""
    from groq import Groq
    from loop.proposer import call_llm
    client = Groq(api_key=groq_key(), max_retries=8)
    return lambda system, user: call_llm(system, user, client=client)


def model_of(summary: dict) -> str:
    return summary.get("model") or "unknown model"


def by_case(results: list[dict]) -> dict:
    """{case id: its results}. A repeated run has one result per case and repeat; an old run has one per case."""
    out = {}
    for r in results:
        out.setdefault(r["id"], []).append(r)
    return out


def case_shares(results: list[dict]) -> dict:
    """{case id: share of its repeats that passed every check}."""
    return {cid: sum(bool(r["all_passed"]) for r in reps) / len(reps) for cid, reps in by_case(results).items()}


def pass_rate(results: list[dict]) -> float:
    """The score: share of cases fully passed, averaged over repeats."""
    shares = case_shares(results)
    return sum(shares.values()) / len(shares) if shares else 0.0


def points(x: float) -> str:
    return "0" if round(x * 100) == 0 else f"{x * 100:+.0f}"


def difference_words(diff: float, low: float, high: float) -> str:
    """A change in pass rate and its 95% interval, for someone who has never heard of either."""
    text = (f"Change: **{points(diff)} points**. Margin of error: with this few test cases, the true change could "
            f"plausibly be anywhere from **{points(low)} to {points(high)} points** (a 95% interval). ")
    if low > 0:
        return text + "The whole range is above zero, so this is a real improvement, not luck."
    if high < 0:
        return text + "The whole range is below zero, so this is a real step backwards."
    return text + "The range includes zero, so **this could easily be chance**."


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
        if not run_is_usable(s):
            continue  # rate-limited or errored runs have meaningless scores; keep them out of the charts
        s.setdefault("subset", "all" if s.get("cases") == 17 else "custom")
        s.setdefault("kind", "manual")
        s.setdefault("started_at", p.name[:15])
        out.append({"path": str(p), "file": p.name, "summary": s, "results": d["results"]})
    return out


def versions() -> list[dict]:
    """Every harness version. Scores from errored or zero-token evals are dropped (see run_is_usable)."""
    out = V.list_versions(V.HISTORY)
    for m in out:
        m["scores"] = {k: v for k, v in (m.get("scores") or {}).items() if run_is_usable(v)}
    return out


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
