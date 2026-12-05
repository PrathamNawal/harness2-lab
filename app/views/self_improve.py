"""Section 3: the Harness² outer loop, live. Also replays any past loop run from its event log."""

import html
import json
import threading

from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

import plotly.graph_objects as go
import streamlit as st

from common import agent_model_factory, proposer_llm, can_write, BAD, BLUE, GOOD, MUTED, ORANGE, SUBSETS, diff_html, explain, has_key, versions
from evals.run_evals import run_is_usable
from loop import versions as V
from loop.outer_loop import STAGES, Loop, list_runs, read_run

from ui import next_step, step_bar  # noqa: E402

PAGE = "views/self_improve.py"
step_bar(PAGE)
st.title("🔁 Watch Kit improve itself")
explain("This is the Harness² loop. Each <b>iteration</b> it reads the failing eval cases, asks a second LLM "
        "(the <b>proposer</b>) to diagnose the root cause and edit the harness, re-runs the evals on that "
        "<b>candidate</b>, and keeps it only if the score goes up. Watch the five stages light up, the diff of the "
        "harness, and the decision.")

def _thread_safe(fn):
    """Let a progress callback draw even when it is called from a worker thread.

    Streamlit only lets the script's own thread draw. Running evals may call our
    callback from a thread pool (and a long-running server can keep an older copy of
    evals/run_evals.py loaded), so attach this script's context to whatever thread calls us."""
    ctx = get_script_run_ctx()

    def wrapped(*a, **k):
        if get_script_run_ctx() is None and ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)
        with _draw_lock:
            return fn(*a, **k)
    return wrapped


_draw_lock = threading.Lock()


STAGE_TXT = {"diagnose": "Read failing cases", "propose": "LLM suggests an edit", "validate": "Edit applies cleanly?",
             "evaluate": "Re-run the evals", "decide": "Keep or reject"}


def stage_bar(current: str | None, done: set):
    cells = []
    for i, s in enumerate(STAGES, 1):
        if s == current:
            style = f"background:{BLUE};color:#fff;border-color:{BLUE};box-shadow:0 0 0 4px #257de033"
        elif s in done:
            style = "background:#eef5ff;color:#14213d;border-color:#9ec3f0"
        else:
            style = "background:#fafafa;color:#888;border-color:#e2e2e2"
        cells.append(f'<div style="flex:1;border:1.5px solid;border-radius:10px;padding:8px 10px;{style}">'
                     f'<div style="font-weight:700">{i} · {s.title()}</div><div style="font-size:12px">{STAGE_TXT[s]}</div></div>')
    st.markdown('<div style="display:flex;gap:8px;margin:6px 0 12px">' + '<div style="align-self:center;color:#aaa">›</div>'.join(cells) + "</div>",
                unsafe_allow_html=True)


def render(events: list[dict], box, where: str = "live"):
    """Draw a loop run (live or replayed) from its events."""
    with box.container():
        start = next((e for e in events if e["type"] == "loop_start"), None)
        if not start:
            st.info("Waiting for the loop to start…")
            return
        st.caption(f"Run `{start['run_id']}` · subset **{start['subset']}** ({len(start['cases'])} cases) · "
                   f"agent `{start['model']}` · proposer `{start['proposer_model']}` · starts from **{start['parent']}**")

        last_stage = next((e for e in reversed(events) if e["type"] == "stage"), None)
        it = last_stage["iteration"] if last_stage else 0
        done = {e["stage"] for e in events if e["type"] == "stage" and e["iteration"] == it}
        ended = any(e["type"] == "loop_end" for e in events)
        stage_bar(None if ended else (last_stage or {}).get("stage"), done if not ended else set(STAGES))

        base = next((e for e in events if e["type"] == "eval_reused"
                     or (e["type"] == "eval_done" and e.get("kind") == "loop-baseline")), None)
        if base:
            s = base["summary"]
            st.markdown(f"**Starting point:** {base['version']} passes {s['cases_passed']}/{s['cases']} cases · mean score **{s['mean_score']:.3f}**"
                        + (" (reused a saved eval, no tokens spent)" if base["type"] == "eval_reused" else ""))
            if not run_is_usable(s):
                st.warning("This starting score isn't real: the baseline eval hit Groq's rate limit and used no tokens, "
                           "so only checks that pass by default counted. Newer versions of the loop re-run such a "
                           "baseline instead of comparing against it.")

        for i in sorted({e["iteration"] for e in events if e.get("iteration")}):
            evs = [e for e in events if e.get("iteration") == i]
            dec = next((e for e in evs if e["type"] == "decision"), None)
            inv = next((e for e in evs if e["type"] == "proposal_invalid"), None)
            stop = next((e for e in events if e["type"] == "stopped"), None)
            head = (f"Iteration {i} · " + (("✓ KEPT " if dec["accepted"] else "✗ REJECTED ") + dec["version"] if dec
                                           else "⚠️ invalid proposal" if inv
                                           else "⏹ stopped, not judged" if stop else "⏳ running…"))
            with st.expander(head, expanded=(i == it)):
                diag = next((e for e in evs if e["type"] == "stage" and e["stage"] == "diagnose"), None)
                if diag:
                    st.markdown(f"**1 · Diagnose** — {diag['text']}  Failing: " + ", ".join(f"`{c}`" for c in diag.get("failing", [])))
                prop = next((e for e in evs if e["type"] == "proposal"), None)
                if prop:
                    st.markdown("**2 · Propose**")
                    st.markdown(f'<div style="border:1px solid #f2c9ae;background:#fff8f3;border-radius:10px;padding:10px 14px">'
                                f'<b>Diagnosis:</b> {html.escape(prop["diagnosis"])}<br><b>Hypothesis:</b> {html.escape(prop.get("hypothesis", ""))}'
                                f'<br><b>Change:</b> {html.escape(prop["change_summary"])}</div>', unsafe_allow_html=True)
                if inv:
                    st.error(f"**3 · Validate** — rejected before testing: {inv['text']}")
                cand = next((e for e in evs if e["type"] == "candidate"), None)
                if cand:
                    st.markdown(f"**3 · Validate** — edits applied → candidate **{cand['version']}** (parent {cand['parent']}). The harness diff:")
                    for d in cand["diff"]:
                        st.markdown(f"`{d['file']}` · +{d['added']} / −{d['removed']} lines")
                        st.markdown(diff_html(d["diff"]), unsafe_allow_html=True)
                cases = [e for e in evs if e["type"] == "case_done"]
                if cases or any(e["type"] == "stage" and e["stage"] == "evaluate" for e in evs):
                    st.markdown(f"**4 · Evaluate** — {len(cases)}/{len(start['cases'])} cases done")
                    for c in cases:
                        mark = "✅" if c["passed"] else "❌"
                        extra = (" · failed: " + "; ".join(c["failed"])) if c["failed"] else ""
                        st.markdown(f"{mark} `{c['case']}` score {c['score']:.2f} · tools: {' → '.join(c['tools']) or 'none'}{extra}"
                                    + (f" · ⚠️ {c['error'][:120]}" if c.get("error") else ""))
                if dec:
                    color = GOOD if dec["accepted"] else BAD
                    st.markdown(f"**5 · Decide**")
                    st.markdown(f'<div style="border:2px solid {color};border-radius:10px;padding:10px 14px">'
                                f'<b style="color:{color}">{"✓ KEPT — now the live harness" if dec["accepted"] else "✗ REJECTED — stays in history only"}</b><br>'
                                f'{html.escape(dec["text"])}<br>'
                                f'Newly passing: {", ".join(dec["fixed"]) or "none"} · Newly failing: {", ".join(dec["broken"]) or "none"} · '
                                f'tokens {dec["parent_tokens"]:,} → {dec["tokens"]:,}</div>', unsafe_allow_html=True)
                    fig = go.Figure(go.Bar(x=[dec["parent"], dec["version"]], y=[dec["parent_score"], dec["score"]],
                                           marker_color=[MUTED, color], text=[f"{dec['parent_score']:.3f}", f"{dec['score']:.3f}"],
                                           textposition="outside", width=0.45,
                                           hovertemplate="%{x}: mean score %{y:.3f}<extra></extra>"))
                    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 1.1], title="mean score"),
                                      plot_bgcolor="white")
                    st.plotly_chart(fig, width="stretch", key=f"bar-{where}-{start['run_id']}-{i}-{len(events)}")

        for e in events:
            if e["type"] == "converged":
                st.success(f"🎯 {e['text']}")
            elif e["type"] == "stopped":
                st.error(f"⏹ {e['text']}")
        end = next((e for e in events if e["type"] == "loop_end"), None)
        if end:
            st.success(f"Loop finished. Live harness is now **{end['live']}**.")


with st.expander("👀 What you'll see (read this first)", expanded=True):
    st.markdown("""
- **One iteration = one attempt at a better playbook.** It goes through 5 stages, shown as a bar that lights up.
- **Diagnose:** the coach reads the report-card situations Kit failed.
- **Propose:** it explains the root cause and suggests 1–3 small edits to Kit's playbook.
- **Validate → Evaluate:** the edits are applied to a copy, and Kit is re-graded on the same situations, live.
- **Decide:** ✓ kept if the score went up (it becomes the live playbook), ✗ rejected if not (kept in history).

**Not the owner?** You can't start a run here (it changes the shared playbook), but **⏪ Replay** shows every past run step by step, and **🌳 Version lineage** shows every playbook version and its diff.
""")

tab_live, tab_replay, tab_lineage = st.tabs(["▶️ Run the loop live", "⏪ Replay a past run", "🌳 Version lineage"])

with tab_live:
    c1, c2, c3 = st.columns(3)
    iters = c1.number_input("Iterations", 1, 6, 2, help="Each iteration = one proposal + one eval of the candidate.")
    subset = c2.selectbox("Score on", ["quick", "holdout", "all"],
                          help="quick = 5 cases (recommended on the free tier). holdout is for checking, not training.")
    n = 17 if subset == "all" else len(SUBSETS[subset])
    c3.metric("Cases per eval", n)
    st.caption(f"Rough cost: ~{n * 6} model requests per iteration. With Groq's free ≈8K tokens/min the loop pauses on rate limits; "
               f"expect several minutes per iteration and roughly {n * 15}K–{n * 25}K tokens of the 200K/day quota. "
               "Cached prompt tokens don't count toward the limit, which helps a lot.")
    if not has_key():
        st.warning("Add your Groq key in the sidebar to run the loop. You can still replay past runs.")
    if not can_write():
        st.info("🔒 On this hosted copy, only the owner can run this (it changes the shared history). Enter the owner passcode in the sidebar, or replay past runs and charts freely.")
    go_btn = st.button("🚀 Start the self-improvement loop", type="primary", disabled=not (has_key() and can_write()))
    st.caption("Leave this tab open while it runs. Stopping midway is safe; the half-tested candidate is marked 'abandoned'.")
    live_box = st.empty()
    if go_btn:
        events: list[dict] = []

        def on_event(ev):
            events.append(ev)
            if ev["type"] in ("stage", "case_done", "proposal", "candidate", "decision", "proposal_invalid",
                              "eval_done", "eval_reused", "converged", "stopped", "loop_end", "loop_start"):
                render(events, live_box)
        try:
            Loop(on_event=_thread_safe(on_event), model_factory=agent_model_factory(), llm=proposer_llm()).run(int(iters), subset)
        except Exception as e:
            st.error(f"The loop stopped with an error: {type(e).__name__}: {e}")
        import persist
        msg = persist.push_safely(f"Loop run {events[0]['run_id'] if events else ''}: live harness {V.live_version()}")
        if msg:
            st.caption(msg)
        st.cache_data.clear()

with tab_replay:
    runs = list_runs()
    if not runs:
        st.info("No loop runs yet. Start one in the first tab; every event is saved to `loop_runs/` and can be replayed here — handy for showing it in an interview without spending tokens.")
    else:
        rid = st.selectbox("Loop run", runs)
        evs = read_run(rid)
        step = st.slider("Step through the run", 1, len(evs), len(evs), help="Drag to replay the loop event by event.")
        st.caption(f"Event {step}/{len(evs)}: `{evs[step - 1]['type']}` at {evs[step - 1]['t']}")
        render(evs[:step], st.empty(), where="replay")

with tab_lineage:
    vers = versions()
    if not vers:
        st.info("No versions yet. The first loop run snapshots the current harness as v000.")
    else:
        st.markdown("Every harness the loop has tried. **✓ kept** versions became the live harness in turn; "
                    "**✗ rejected** ones stay here so you can see what didn't work.")
        sub = st.selectbox("Score shown", ["quick", "holdout", "all"], key="lin-sub")
        xs, ys, cols, texts = [], [], [], []
        for m in vers:
            sc = m.get("scores", {}).get(sub, {}).get("mean_score")
            if sc is None:
                continue
            xs.append(m["id"]); ys.append(sc)
            cols.append({"accepted": GOOD, "rejected": BAD, "baseline": BLUE}.get(m["status"], MUTED))
            texts.append(f"{m['status']}: {m.get('change_summary', '')}")
        if xs:
            fig = go.Figure()
            kept = [(x, y) for x, y, m in zip(xs, ys, [m for m in vers if m.get('scores', {}).get(sub)]) if m["status"] in ("baseline", "accepted")]
            if kept:
                fig.add_trace(go.Scatter(x=[k[0] for k in kept], y=[k[1] for k in kept], mode="lines", line=dict(color=BLUE, width=2),
                                         name="live harness over time", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=13, color=cols, line=dict(color="white", width=2)),
                                     text=texts, name="versions", hovertemplate="%{x} · %{y:.3f}<br>%{text}<extra></extra>"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(range=[0, 1.05], title=f"mean score ({sub})"),
                              plot_bgcolor="white", title="Score of every version", showlegend=True,
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")
            st.caption("Dot colour: blue = baseline, green ✓ = kept, red ✗ = rejected. The line follows the live harness.")
        st.dataframe([{"version": m["id"], "parent": m.get("parent"), "status": m["status"],
                       "score": m.get("score", m.get("scores", {}).get(sub, {}).get("mean_score")),
                       "parent score": m.get("parent_score"), "change": m.get("change_summary"),
                       "why": m.get("decision") or m.get("error", "")} for m in vers],
                     width="stretch", hide_index=True)
        a, b = st.columns(2)
        ids = [m["id"] for m in vers]
        va = a.selectbox("Compare from", ids, index=0)
        vb = b.selectbox("to", ids, index=len(ids) - 1)
        d = V.diff(V.read_files(V.HISTORY / va), V.read_files(V.HISTORY / vb))
        if not d:
            st.caption("No differences.")
        for x in d:
            st.markdown(f"`{x['file']}` · +{x['added']} / −{x['removed']}")
            st.markdown(diff_html(x["diff"]), unsafe_allow_html=True)
        m = next(m for m in vers if m["id"] == vb)
        if m.get("diagnosis"):
            st.markdown(f"**Why {vb} was proposed:** {m['diagnosis']}")

next_step(PAGE)
