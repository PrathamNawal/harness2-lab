"""Section 4: how the evals are defined and scored, and how scores move across runs and harness versions."""

import json
import threading

from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import (agent_model_factory, can_write, run_is_usable, versions, AQUA, BAD, BLUE, CHECK_WORDS, GOOD, MUTED, ORANGE, SUBSETS, VIOLET, explain, harness_choices,
                    has_key, load_cases, load_results)
from agent.harness import load_harness
from evals.run_evals import DailyLimitReached, evaluate
from evals.run_evals import load_cases as eval_cases

from ui import next_step, step_bar  # noqa: E402

PAGE = "views/evals.py"
step_bar(PAGE)
st.title("📊 Kit's report card (the evals)")
explain("An <b>eval case</b> is a scripted customer conversation plus <b>checks</b> on what the agent did. "
        "A case's score is the share of its checks that passed; a run's score is the mean over its cases. "
        "This score is the only signal the self-improvement loop optimises, so how it's defined decides what 'better' means.")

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


cases = load_cases()
runs = load_results()
# ---------------------------------------------------------------- report card summary
st.markdown("#### 📋 Latest grades")
if runs:
    latest = {}
    for r in runs:
        latest[r["summary"]["subset"]] = r
    cols = st.columns(max(1, min(3, len(latest))))
    for col, (sub_name, r) in zip(cols, list(latest.items())[-3:]):
        s_ = r["summary"]
        col.metric(f"{sub_name} set · playbook {s_['harness']}", f"{s_['cases_passed']}/{s_['cases']} passed",
                   f"mean score {s_['mean_score']:.2f}", delta_color="off")
        fails = [x for x in r["results"] if not x["all_passed"]]
        for x in fails[:4]:
            col.markdown(f"❌ **{x['id']}** — {x['description']}")
        if not fails:
            col.markdown("✅ Every situation passed.")
    st.caption("Each ❌ is a situation Kit gets wrong. Those are exactly what the self-improvement loop (Step 4) tries to fix. "
               "Open *Inspect a run* to read the conversation and see which check failed.")
else:
    st.info("No grades yet. Use **Run the report card** below (owner) to grade Kit, or start the self-improvement loop in Step 4.")

tab_def, tab_charts, tab_run, tab_detail = st.tabs(["📐 How grading works", "📈 Scores over time", "▶️ Run the report card", "🔍 Inspect a run"])

# ---------------------------------------------------------------- definitions
with tab_def:
    st.markdown("#### The five kinds of check")
    st.dataframe([{"check": k, "in plain words": v[0], "what it means": v[1]} for k, v in CHECK_WORDS.items()],
                 width="stretch", hide_index=True)
    st.markdown("Checks score **actions over wording** on purpose: whether the agent *refunded* or *escalated* is what matters, "
                "and it's cheap and deterministic to check. Tone and helpfulness aren't scored (an LLM judge could add that later).")

    st.markdown("#### The cases")
    def groups(cid):
        return ", ".join(g for g in ("quick", "holdout") if cid in SUBSETS[g]) or "full only"
    st.dataframe([{"id": c["id"], "scenario": c["description"], "sets": groups(c["id"]),
                   "checks": sum(len(v) for v in c["checks"].values()), "turns": len(c["turns"])} for c in cases],
                 width="stretch", hide_index=True)
    st.caption("quick = what the loop trains on · holdout = never shown to the loop, used to check that gains generalise · "
               "the full set (all 17) includes both plus 7 more.")

    cid = st.selectbox("Open a case", [c["id"] for c in cases])
    case = next(c for c in cases if c["id"] == cid)
    a, b = st.columns([1.1, 1])
    with a:
        st.markdown(f"**{case['description']}**")
        for t in case["turns"]:
            with st.chat_message("user"):
                st.write(t)
        st.caption("The customer's turns are fixed: the same words every run, so scores are comparable.")
    with b:
        st.markdown("**Checks**")
        for kind, items in case["checks"].items():
            for it in items:
                st.markdown(f"- **{CHECK_WORDS[kind][0]}:** `{json.dumps(it) if isinstance(it, dict) else it}`")
        st.markdown("**How it scored in each saved run**")
        hist = [(r["summary"]["harness"], r["summary"]["started_at"], x) for r in runs for x in r["results"] if x["id"] == cid]
        if hist:
            for h, t, x in hist[-8:]:
                st.markdown(f"{'✅' if x['all_passed'] else '❌'} `{h}` · {t} · {x['score']:.2f}")
        else:
            st.caption("Not run yet.")
    with st.expander("Raw JSON of this case (evals/cases.jsonl)"):
        st.code(json.dumps(case, indent=2), language="json")

# ---------------------------------------------------------------- charts
with tab_charts:
    if not runs:
        st.info("No eval runs saved yet. Run one in the **Run evals** tab, or start the loop in section 3. "
                "Every run lands in `evals/results/` and shows up here.")
    else:
        df = pd.DataFrame([{**r["summary"], "file": r["file"],
                            "tokens": r["summary"]["input_tokens"] + r["summary"]["output_tokens"]} for r in runs])
        df["when"] = pd.to_datetime(df["started_at"], errors="coerce")
        df["run #"] = range(1, len(df) + 1)
        subs = sorted(df["subset"].unique())
        sub = st.radio("Eval set", subs, index=subs.index("quick") if "quick" in subs else 0, horizontal=True,
                       help="Only compare scores on the same set of cases.")
        d = df[df["subset"] == sub].copy()
        d["run #"] = range(1, len(d) + 1)

        k1, k2, k3, k4 = st.columns(4)
        best = d.loc[d["mean_score"].idxmax()]
        k1.metric("Runs on this set", len(d))
        k2.metric("Best mean score", f"{best['mean_score']:.3f}", help=f"harness {best['harness']}")
        k3.metric("First → latest", f"{d.iloc[-1]['mean_score']:.3f}", f"{d.iloc[-1]['mean_score'] - d.iloc[0]['mean_score']:+.3f}")
        k4.metric("Cases fully passed (latest)", f"{int(d.iloc[-1]['cases_passed'])}/{int(d.iloc[-1]['cases'])}")

        # 1. score over runs, coloured by what kind of run it was
        kind_color = {"loop-baseline": BLUE, "loop-candidate": ORANGE, "manual": AQUA}
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d["run #"], y=d["mean_score"], mode="lines", line=dict(color="#c8ccd4", width=2),
                                 hoverinfo="skip", showlegend=False))
        for kind, g in d.groupby("kind"):
            fig.add_trace(go.Scatter(x=g["run #"], y=g["mean_score"], mode="markers+text", name=kind,
                                     marker=dict(size=12, color=kind_color.get(kind, VIOLET), line=dict(color="white", width=2)),
                                     text=g["harness"], textposition="top center", textfont=dict(size=10, color="#444"),
                                     customdata=g[["harness", "cases_passed", "cases", "started_at"]],
                                     hovertemplate="run %{x} · %{customdata[0]}<br>mean %{y:.3f} · %{customdata[1]}/%{customdata[2]} passed<br>%{customdata[3]}<extra></extra>"))
        fig.update_layout(title="Mean score of every eval run (labels = harness version)", height=360, plot_bgcolor="white",
                          yaxis=dict(range=[0, 1.08], title="mean score", gridcolor="#eee"), xaxis=dict(title="run", dtick=1),
                          margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        st.caption("blue = a version's first score in a loop run · orange = a candidate the loop tested · aqua = a run you started by hand.")

        # 2. best score per harness version
        per_v = d.groupby("harness", sort=False)["mean_score"].max().reset_index()
        status = {m["id"]: m["status"] for m in versions()}
        per_v["status"] = per_v["harness"].map(lambda v: status.get(v, "other"))
        fig2 = px.bar(per_v, x="harness", y="mean_score", color="status", text=per_v["mean_score"].map(lambda v: f"{v:.2f}"),
                      color_discrete_map={"baseline": BLUE, "accepted": GOOD, "rejected": MUTED, "other": VIOLET})
        fig2.update_traces(width=0.5, hovertemplate="%{x}: best mean %{y:.3f}<extra></extra>")
        fig2.update_layout(title="Best score per harness version", height=300, plot_bgcolor="white",
                           yaxis=dict(range=[0, 1.1], title="mean score", gridcolor="#eee"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig2, width="stretch")
        st.caption("blue = baseline · green = kept by the loop · grey = rejected by the loop (it stays in history).")

        # 3. heatmap: which cases pass in which run
        rows = {}
        labels = []
        for r in [r for r in runs if r["summary"]["subset"] == sub]:
            lab = f"{r['summary']['harness']} · {r['summary']['started_at'][5:16]}"
            labels.append(lab)
            for x in r["results"]:
                rows.setdefault(x["id"], {})[lab] = x["score"]
        hm = pd.DataFrame(rows).T.reindex(columns=labels)
        fig3 = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=hm.index, zmin=0, zmax=1,
                                    colorscale=[[0, "#f28b8b"], [0.5, "#f7d77a"], [1, "#2f9e44"]], xgap=2, ygap=2,
                                    colorbar=dict(title="case score"),
                                    hovertemplate="%{y}<br>%{x}<br>score %{z:.2f}<extra></extra>"))
        fig3.update_layout(title="Which cases pass, run by run", height=120 + 28 * len(hm), plot_bgcolor="white",
                           margin=dict(l=10, r=10, t=40, b=10), xaxis=dict(tickangle=-30))
        st.plotly_chart(fig3, width="stretch")
        st.caption("Green = all checks passed, red = none. Read across a row to see a case get fixed (or broken) as the harness changes.")

        # 4. tokens
        fig4 = px.bar(d, x="run #", y="tokens", hover_data=["harness"])
        fig4.update_traces(marker_color=MUTED, hovertemplate="run %{x} · %{customdata[0]}<br>%{y:,} tokens<extra></extra>")
        fig4.update_layout(title="Tokens used per run (cost)", height=260, plot_bgcolor="white",
                           yaxis=dict(gridcolor="#eee"), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig4, width="stretch")
        with st.expander("Table view"):
            st.dataframe(d[["run #", "started_at", "harness", "kind", "cases_passed", "cases", "mean_score", "tokens", "errors", "file"]],
                         width="stretch", hide_index=True)

# ---------------------------------------------------------------- run
with tab_run:
    st.markdown("Score any harness version on any set of cases. Use **holdout** after a loop run to check the gain is real.")
    ch = harness_choices()
    label = st.selectbox("Harness", list(ch))
    sub = st.selectbox("Cases", ["quick", "holdout", "all"], key="run-sub")
    todo = eval_cases(subset=sub)
    st.caption(f"{len(todo)} cases, run one at a time to respect Groq's free limits.")
    if not has_key():
        st.warning("Add your Groq key in the sidebar to run evals.")
    if not can_write():
        st.info("🔒 On this hosted copy, only the owner can run this (it changes the shared history). Enter the owner passcode in the sidebar, or replay past runs and charts freely.")
    if st.button("▶️ Run the report card", type="primary", disabled=not (has_key() and can_write())):
        h = load_harness(ch[label])
        bar = st.progress(0.0, text="Starting…")
        log = st.container()
        done = []

        def on_case(r):
            done.append(r)
            bar.progress(len(done) / len(todo), text=f"{len(done)}/{len(todo)} · {r['id']}")
            log.markdown(f"{'✅' if r['all_passed'] else '❌'} `{r['id']}` {r['score']:.2f}"
                         + ("".join(f"  \n  ✗ {c['check']}" for c in r["checks"] if not c["passed"]))
                         + (f"  \n  ⚠️ {r['error'][:200]}" if r["error"] else ""))
        try:
            out = evaluate(h, todo, on_case=_thread_safe(on_case), subset=sub, kind="manual", model_factory=agent_model_factory())
            s = out["summary"]
            if not run_is_usable(s):
                st.warning(f"{s['errors']} of {s['cases']} cases hit errors (usually Groq's rate limit), so this run's score "
                           "isn't meaningful and is left out of the charts. Wait a minute and try again.")
            else:
                st.success(f"{h.name}: {s['cases_passed']}/{s['cases']} passed · mean score {s['mean_score']:.3f} · "
                           f"{s['input_tokens'] + s['output_tokens']:,} tokens. Saved to evals/results/.")
        except DailyLimitReached as e:
            st.error(f"Groq's daily free quota is used up; try again tomorrow. ({e})")
        import persist
        msg = persist.push_safely(f"Eval run: {h.name} on {sub}")
        if msg:
            st.caption(msg)
        st.cache_data.clear()

# ---------------------------------------------------------------- detail
with tab_detail:
    if not runs:
        st.info("No runs yet.")
    else:
        pick = st.selectbox("Run", [r["file"] for r in reversed(runs)])
        r = next(x for x in runs if x["file"] == pick)
        s = r["summary"]
        st.markdown(f"**{s['harness']}** · {s['subset']} · {s['cases_passed']}/{s['cases']} passed · mean **{s['mean_score']:.3f}** · "
                    f"{s['input_tokens'] + s['output_tokens']:,} tokens")
        for x in r["results"]:
            with st.expander(f"{'✅' if x['all_passed'] else '❌'} {x['id']} · {x['score']:.2f} · {x['description']}"):
                c1, c2 = st.columns([1.3, 1])
                with c1:
                    st.markdown("**Transcript**")
                    for step in x["trace"]:
                        if step["type"] == "user":
                            st.markdown(f"🧑 **Customer:** {step['text']}")
                        elif step["type"] == "tool_call":
                            st.markdown(f"&nbsp;&nbsp;🔧 `{step['name']}({json.dumps(step['input'])[:160]})`" + (" ⚠️" if step.get("is_error") else ""))
                        elif step["type"] == "assistant":
                            st.markdown(f"🤖 **Agent:** {step['text']}")
                with c2:
                    st.markdown("**Checks**")
                    for c in x["checks"]:
                        st.markdown(f"{'✅' if c['passed'] else '❌'} {c['check']}")
                    st.markdown("**Actions logged**")
                    st.code(json.dumps(x["actions"], indent=1) if x["actions"] else "none", language="json")
                    if x.get("error"):
                        st.error(x["error"])

next_step(PAGE, "Watch the loop read these failures and rewrite Kit's playbook to fix them.")
